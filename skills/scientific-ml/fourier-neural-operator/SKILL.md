---
name: fourier-neural-operator
domain: scientific-ml
maturity: draft
tools:
  - neuraloperator
  - PyTorch
  - numpy
  - scipy
tested_versions:
  # Documented, not execution-verified here: neuraloperator 2.0.0 (PyPI, import name
  # neuralop; requires-python >=3.9; PyTorch is a user-installed prerequisite).
  neuraloperator: "unknown"
  # Execution-verified: numpy data generation, spectral-convolution mechanics, rollout and
  # physics diagnostics (Workflows 1, 3, 4, 5) ran with these versions (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
requires_gpu: true
estimated_runtime: hours-to-days
---

# Fourier Neural Operator

## Description

This skill covers Fourier neural operators (FNOs) for learning parametric PDE solution operators in materials and continuum problems. It includes:

- operator learning versus regression, and spectral convolution with mode truncation;
- lifting and projection layers, grids, periodicity, padding, and aliasing;
- dataset design from classical solvers (Allen–Cahn, Cahn–Hilliard, diffusion);
- training with the `neuraloperator` library;
- resolution transfer and its limits;
- direct versus autoregressive prediction and long-horizon error;
- physics-informed regularization and conservation and boundary diagnostics;
- out-of-distribution parameters and initial conditions;
- comparison against classical solvers and PINNs.

Invoke it when many PDE solves with varying inputs are needed and a classical solver can generate training data.

## Domain Context

**What an FNO learns.** An FNO approximates a map between function spaces, G: a(x) ↦ u(x), such as initial condition to later state, or coefficient field to solution. It is not a pointwise regression from scalars to scalars. In the architecture of Li et al. (ICLR 2021):

1. A local lifting P maps input channels to a hidden width.
2. Several Fourier layers update the hidden field as v ← σ(W v + F⁻¹(R · F v)). The FFT F keeps only the lowest k_max modes, which are multiplied by learned complex weights R; higher modes are dropped. W is a pointwise linear map.
3. A local projection Q maps back to output channels.

The paper states that the FFT requires a uniform discretization. It reports that pointwise W helps represent non-periodic boundaries, but it does not discuss padding. The library's `domain_padding` option exists for non-periodic data.

**Resolution transfer is not physical validity.** Because the learned weights act on Fourier modes rather than grid points, the same model can be evaluated on a finer grid ("zero-shot super-resolution"). The paper demonstrates this for Navier–Stokes, training at 64×64×20 and evaluating at 256×256×80. Three limits apply:

- **It is not a convergence study.** Evaluating at a finer grid does not add information the training data lacked. The output is still band-limited by what the network learned.
- **Aliasing breaks the equivalence.** Pointwise nonlinearities create frequencies above k_max, which alias on coarse grids. Bartolucci et al. (NeurIPS 2023) show FNO layers need not be representation-equivalent across resolutions.
- **Discretization matters in the data.** Data generated on different grids or solvers carries different discretization error. Resolution transfer says nothing about mesh independence of the reference data.

**Data hunger and robustness.** The FNO paper needed about 10,000 training pairs for its hardest Navier–Stokes case. Lu et al. (CMAME 2022) compared FNO and DeepONet on 16 benchmarks and found comparable accuracy once both were extended. FNO degraded strongly with complex geometries and with small input noise; they report an error increase of orders of magnitude at 0.1% Gaussian noise for some problems. [EXPERT REVIEW NEEDED: noise sensitivity for phase-field-type inputs specifically has not been benchmarked here]

**Where FNOs fit in materials work:** parametric phase-field, diffusion, or elasticity solves on regular (often periodic) grids, where hundreds to thousands of classical simulations are affordable as training data and the model is then reused many times. Examples include rapid sweeps over mobilities, compositions, or initial microstructures; surrogate-driven design loops; and uncertainty propagation.

## When to Use This Skill

- Use when the same PDE must be solved for many inputs (initial conditions, coefficient fields, parameters) on a regular grid.
- Use when a classical solver can produce a few hundred to several thousand training trajectories.
- Use when inference speed is the bottleneck: Bayesian inversion, optimization loops, or ensemble uncertainty propagation.
- Use when the domain is periodic or can be padded, and the quantities of interest are reasonably smooth or band-limited.
- Use when you need to compare a data-driven operator against PINN or classical baselines on the same benchmark.

## When Not to Use This Skill

- **For a single forward solve.** A classical solver is faster to set up and validate.
- **On irregular geometries or unstructured meshes without adaptation.** The FFT requires uniform grids; consider DeepONet, graph-based operators, or geometry-aware variants.
- **When training data are scarce or noisy.** FNO accuracy degrades with few samples and with input noise.
- **When extrapolation in parameters, physics, or time horizon is the goal.** Operators interpolate within the training distribution.
- **When resolution transfer is the evidence.** It does not establish physical validity or mesh convergence.
- **When sharp interfaces must be resolved at many grid points per width.** Truncated modes smooth sharp features unless k_max is large, which costs data and memory.

## Core Concepts

- **Operator learning:** Learning G mapping an input function to an output function, trained on discretized pairs (a_i, u_i) generated by a solver.
- **Spectral convolution:** FFT → multiply the lowest k_max modes by learned complex weights (mixing channels per mode) → zero the rest → inverse FFT. It is a global convolution with a learned, band-limited kernel.
- **Mode truncation k_max:** It must be below the Nyquist limit of every grid used. It sets the finest resolvable spatial scale.
- **Lifting/projection:** Pointwise maps between physical channels and hidden width. Coordinates are often appended as extra input channels ("positional embedding").
- **Periodicity and padding:** The DFT assumes periodicity. Non-periodic data wrap around and create boundary artifacts unless the domain is padded or the problem is periodic.
- **Aliasing:** Content above a grid's Nyquist frequency folds into lower modes. It matters when the folded frequency lands inside the retained band.
- **Direct versus autoregressive:** A direct model maps a(x) → u(x, T). An autoregressive model learns a one-step map u_t → u_{t+Δ} and is rolled out. Rollouts accumulate error.
- **Physics-informed regularization:** Adding PDE residual, energy, or conservation penalties to the data loss. It reduces but does not remove the need for data.
- **Relative L² / H¹ losses:** Normalized errors over the field. H¹ also penalizes gradient errors. The library's `H1Loss` assumes periodic boundaries by default.

## Key Workflows

### Workflow 1: Build a parametric PDE dataset from a classical solver

**Inputs:** PDE, parameter ranges, initial-condition distribution, grid, and solver settings.
**Outputs:** paired arrays (input fields, output fields), with a manifest of parameters and seeds.
**Checks:** the solver is converged at the training grid, and splits are by trajectory or parameter, never by time step of one trajectory.

```python
# Execution-verified (numpy 2.5.2): periodic semi-implicit spectral Allen-Cahn and Gaussian
# random-field initial conditions; outputs stay in [-1, 1] and the discrete energy decreases.
import numpy as np


def grf_1d(n_samples, n, length_scale, rng, L=2 * np.pi):
    """Periodic Gaussian random fields with a squared-exponential spectrum (unit std)."""
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    amp = np.exp(-0.5 * (k * length_scale) ** 2)
    coef = (rng.normal(size=(n_samples, len(k))) + 1j * rng.normal(size=(n_samples, len(k)))) * amp
    coef[:, 0] = 0.0
    f = np.fft.irfft(coef, n=n, axis=-1)
    return f / f.std(axis=-1, keepdims=True)


def allen_cahn_1d(u0, eps, dt, n_steps, L=2 * np.pi):
    """u_t = eps^2 u_xx + u - u^3, periodic; diffusion treated implicitly."""
    n = u0.shape[-1]
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    u = u0.copy()
    for _ in range(n_steps):
        u = np.fft.irfft(np.fft.rfft(u + dt * (u - u**3), axis=-1) / (1.0 + dt * eps**2 * k**2),
                         n=n, axis=-1)
    return u


rng = np.random.default_rng(0)
a = 0.5 * grf_1d(1200, 256, length_scale=0.5, rng=rng)     # inputs: initial conditions
u = allen_cahn_1d(a, eps=0.05, dt=0.01, n_steps=100)        # outputs: state at T = 1.0
# Split by sample (each sample is an independent trajectory), then save with the manifest.
```

For 2D or 3D phase-field data, use the solver and convergence practice of the phase-field skills. Record η/dx, the time step, and the solver version in the manifest.

### Workflow 2: Train an FNO with `neuraloperator`

```python
# NOT EXECUTED HERE. API per neuraloperator 2.0.0 source (neuralop/models/fno.py,
# neuralop/losses). The constructor order changed in 1.0.0 and FNO1d/2d/3d were removed
# in 2.0.0: check the installed version.
import torch
from neuralop.models import FNO
from neuralop.losses import LpLoss

device = "cuda" if torch.cuda.is_available() else "cpu"
model = FNO(n_modes=(32,), in_channels=1, out_channels=1, hidden_channels=64,
            n_layers=4, domain_padding=None).to(device)   # use domain_padding for non-periodic data
loss_fn = LpLoss(d=1, p=2)                                  # relative L2 over the 1D field

x_tr = torch.tensor(a[:1000, None, :], dtype=torch.float32)  # (batch, channel, n)
y_tr = torch.tensor(u[:1000, None, :], dtype=torch.float32)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=100, gamma=0.5)
for epoch in range(500):
    perm = torch.randperm(len(x_tr))
    for idx in perm.split(32):
        xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    sched.step()
```

- Choose `n_modes` below Nyquist on *every* grid you will evaluate.
- The library's `Trainer` and dataset loaders (`load_darcy_flow_small`, `load_navier_stokes_pt`) are alternatives. Their signatures are documented in the 2.0.0 source.
- Report the training-set size, the number of parameters, the training curve, and the held-out error distribution, not only the mean.

### Workflow 3: Resolution transfer and aliasing check

Resolution transfer is a property to *test*, not assume. The spectral layer itself is resolution-consistent for band-limited inputs. Aliased content that folds into retained modes breaks it.

```python
# Execution-verified (numpy 2.5.2): identical outputs on 64- and 128-point grids for
# band-limited input (diff ~1e-15); content at k = 60 folds to k = 4 on the 64-grid and
# changes the output by 0.38.
import numpy as np


def spectral_conv_1d(v, weights):
    """v: (c_in, n); weights: complex (c_in, c_out, k_max)."""
    n, k_max = v.shape[-1], weights.shape[-1]
    if k_max > n // 2 + 1:
        raise ValueError("k_max exceeds the Nyquist limit of this grid")
    v_hat = np.fft.rfft(v, axis=-1)
    out = np.zeros((weights.shape[1], n // 2 + 1), dtype=complex)
    out[:, :k_max] = np.einsum("ik,iok->ok", v_hat[:, :k_max], weights)
    return np.fft.irfft(out, n=n, axis=-1)
```

Protocol for a trained model:

1. Generate test data with the *reference solver* at the coarse grid, the training grid, and a finer grid, for the same inputs.
2. Evaluate the model at each grid, and compare against the solver at the same grid.
3. Report the error against grid. Improvement at finer grids is not expected; stability is the goal.
4. Repeat with inputs containing higher-frequency content than training. Rising errors indicate aliasing or out-of-distribution failure.

### Workflow 4: Autoregressive rollout validation

**Inputs:** a learned one-step map and reference trajectories for held-out initial conditions.
**Output:** error against step, with a horizon at which the error exceeds the tolerance.

```python
# Execution-verified (numpy 2.5.2): a linear one-step operator with ~6% one-step error grew
# to >100% error within 5 rollout steps and diverged thereafter.
import numpy as np


def relative_l2(pred, ref, axis=-1):
    return np.linalg.norm(pred - ref, axis=axis) / np.linalg.norm(ref, axis=axis)


def rollout_errors(step_fn, u0, ref_traj):
    u, errs = u0.copy(), []
    for ref in ref_traj:
        u = step_fn(u)
        errs.append(float(np.mean(relative_l2(u, ref))))
    return np.array(errs)
```

- Report the one-step error *and* the rollout error. One-step accuracy does not predict rollout stability.
- Mitigations:
  - multi-step (pushforward) training losses;
  - noise injection during training;
  - predicting increments rather than states;
  - periodic re-anchoring to a solver, for diagnosis only.
- Test beyond the training horizon separately from within-horizon performance.

### Workflow 5: Physics diagnostics on predictions

Field error against data does not reveal physical violations. Evaluate the governing equations on the predictions.

```python
# Execution-verified (numpy 2.5.2): exact solver steps give residual ~5e-16 and monotone
# energy decay; a 1%-noise "prediction" gives a step residual of ~2%.
import numpy as np


def ac_energy_1d(u, eps, L=2 * np.pi):
    """Ginzburg-Landau energy sum[eps^2/2 |u_x|^2 + (1-u^2)^2/4] dx, periodic."""
    dx = L / u.shape[-1]
    ux = (np.roll(u, -1, -1) - u) / dx
    return np.sum(0.5 * eps**2 * ux**2 + 0.25 * (1 - u**2) ** 2, axis=-1) * dx


def ac_step_residual(u_now, u_next, eps, dt, L=2 * np.pi):
    """Relative residual of the semi-implicit spectral step used to generate the data."""
    n = u_now.shape[-1]
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    lhs = (1.0 + dt * eps**2 * k**2) * np.fft.rfft(u_next, axis=-1)
    rhs = np.fft.rfft(u_now + dt * (u_now - u_now**3), axis=-1)
    return np.linalg.norm(lhs - rhs, axis=-1) / np.linalg.norm(rhs, axis=-1)
```

Checks by problem type:

- **Allen–Cahn:** the energy must not increase, and values must stay in the physical range.
- **Cahn–Hilliard:** the mean concentration must be conserved to solver precision.
- **Diffusion:** total mass must be conserved, and maximum-principle bounds must hold.
- **Non-periodic problems:** compute boundary-condition errors on the boundary nodes separately.

Physics-informed regularization adds such residuals to the loss. Weight and monitor them as in PINN practice.

### Workflow 6: Out-of-distribution testing and comparison with baselines

1. Define test families explicitly:
   - in-distribution;
   - shifted parameters (e.g. smaller ε, which gives sharper interfaces);
   - rougher or longer-correlated initial fields;
   - longer horizons.
2. Report error distributions per family. In this skill's linear-operator baseline tests, error on rougher inputs was about 10–20× the in-distribution error.
3. Compare against:
   - the classical solver: accuracy, wall-clock per solve, and cost to generate the training data;
   - a DeepONet or POD-DeepONet baseline on identical splits;
   - a PINN where the use case is inverse or data-sparse.
4. State the amortization: the number of inference calls needed before training plus data generation pays off.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Resolution transfer taken as validation | Claims of mesh independence from super-resolution plots | Band-limited model evaluated on finer grid | Compare to solver at each grid | Report error vs grid; do not claim convergence |
| Aliasing | Error jumps on coarse grids or for rough inputs | High-frequency content folds into retained modes | Spectral content of inputs/activations; multi-grid test | Lower k_max relative to grid; anti-aliasing; finer training grid |
| Boundary artifacts | Errors concentrated at domain edges | Non-periodic data treated as periodic | Error map near boundaries | Domain padding; periodic reformulation; boundary-aware model |
| Over-smoothed interfaces | Interface widths too large; small features vanish | k_max too low for sharp fields | Interface width vs reference | Increase modes or resolution; consider other architectures |
| Rollout divergence | Error grows exponentially with steps | Autoregressive error accumulation | Error vs step on held-out trajectories | Multi-step training, noise injection, increment prediction |
| Leakage across splits | Excellent test error, poor new trajectories | Time steps of one trajectory in train and test | Audit split keys | Split by trajectory/parameter |
| Out-of-distribution failure | Large errors for new parameters/IC families | Training distribution too narrow | Per-family error tables | Broaden data; restrict claims to tested families |
| Physics violation | Energy increase, mass drift, out-of-range values | Data loss only | Residual and invariants on predictions | Add physics penalties; post-hoc projection; reject predictions |
| API mismatch | Constructor errors or silent wrong defaults | Code written for another neuraloperator version | Check installed version vs constructor | Pin version; follow its source |
| Noise sensitivity | Large errors for slightly noisy inputs | FNO sensitivity reported for noisy inputs | Inject small noise into test inputs | Train with noise; denoise inputs; compare DeepONet |

## Best Practices

- Generate training data with a converged solver. Record solver, grid, time step, and parameters per sample.
- Split by trajectory or parameter set, never by time step within a trajectory.
- Keep k_max below Nyquist on every evaluation grid. Test resolution transfer instead of assuming it.
- Report one-step and rollout errors, per out-of-distribution family, with distributions.
- Evaluate PDE residuals, energy decay, and conservation on predictions, not only data error.
- Compare against a classical solver (accuracy and cost, including data generation) and a DeepONet baseline.
- Pin the `neuraloperator` version. Its constructor changed across 0.2, 0.3, 1.0, and 2.0.
- State the amortization point at which the surrogate becomes cheaper than solving directly.

## Integration with Other Skills

- **[pinns-scientific-ml](../pinns-scientific-ml/SKILL.md):** PINNs solve one problem through residual minimization; FNOs learn a family of solutions from data. Shared practice covers loss balancing and validation.
- **[deeponet-workflow](../deeponet-workflow/SKILL.md):** The main alternative operator architecture. Use identical datasets and splits for comparisons.
- **[phase-field-workflow](../../phase-field-microstructure/phase-field-workflow/SKILL.md):** Supplies converged phase-field solvers and observables for training data and validation.
- **[neural-microstructure-validation](../../phase-field-microstructure/neural-microstructure-validation/SKILL.md):** Grain-level, event, and constraint metrics for FNO surrogates of microstructure evolution.
- **[fem-multiphysics](../../continuum-modeling/fem-multiphysics/SKILL.md):** Classical solvers and convergence practice for generating diffusion and elasticity training data.
- **[surrogate-validation](../../surrogate-active-learning/surrogate-validation/SKILL.md):** Leakage-safe splits, calibration, and applicability-domain checks for surrogate predictions.
- **[reproducibility-workflow](../../scientific-data/reproducibility-workflow/SKILL.md):** Versioning of datasets, solver settings, model checkpoints, and library versions.

## Key References

1. Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). *Fourier Neural Operator for Parametric Partial Differential Equations.* International Conference on Learning Representations (ICLR 2021). https://arxiv.org/abs/2010.08895
2. Kovachki, N., Li, Z., Liu, B., Azizzadenesheli, K., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2023). *Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs.* Journal of Machine Learning Research, 24(89), 1-97. https://www.jmlr.org/papers/v24/21-1524.html
3. Lu, L., Meng, X., Cai, S., Mao, Z., Goswami, S., Zhang, Z., & Karniadakis, G. E. (2022). *A comprehensive and fair comparison of two neural operators (with practical extensions) based on FAIR data.* Computer Methods in Applied Mechanics and Engineering, 393, 114778. https://doi.org/10.1016/j.cma.2022.114778
4. Bartolucci, F., de Bézenac, E., Raonić, B., Molinaro, R., Mishra, S., & Alaifari, R. (2023). *Representation Equivalent Neural Operators: a Framework for Alias-free Operator Learning.* Advances in Neural Information Processing Systems 36. https://doi.org/10.52202/075280-3051
5. Fanaskov, V., & Oseledets, I. (2023). *Spectral Neural Operators.* Doklady Mathematics, 108, S226-S232. https://doi.org/10.1134/S1064562423701107
6. neuraloperator contributors. *neuraloperator: Learning in infinite dimensions with neural operators* (v2.0.0). GitHub. https://github.com/neuraloperator/neuraloperator
