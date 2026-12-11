---
name: deeponet-workflow
domain: scientific-ml
maturity: draft
tools:
  - DeepXDE
  - PyTorch
  - numpy
  - scipy
tested_versions:
  # Documented, not execution-verified here: DeepXDE 1.15.1 (PyPI; backends TF1-compat,
  # TF2, PyTorch >= 2.0, JAX, Paddle; DeepONet classes are not available on the JAX backend).
  DeepXDE: "unknown"
  # Execution-verified: GRF sampling, sensor handling, POD-DeepONet baseline and the
  # generalization/sensor-density study (Workflows 1, 2, 5) ran with these (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
requires_gpu: false
estimated_runtime: hours-to-days
---

# DeepONet Workflow

## Description

This skill covers deep operator networks (DeepONets) for learning maps from input functions to output fields. It includes:

- branch and trunk networks, input-function sampling, and sensor placement;
- coordinate queries and the latent basis;
- stacked, unstacked, and POD variants, and multiple outputs;
- time-dependent and parametric PDE operators, and physics-informed DeepONet;
- sparse and irregular output sampling;
- the difference between interpolation and generalization to genuinely unseen input functions;
- sensitivity to sensor density and uncertainty estimation;
- comparison with FNO, PINNs, and classical surrogates.

Applications covered are diffusion, phase-field evolution, and continuum mechanics. Invoke it when outputs must be queried at arbitrary coordinates, on irregular meshes, or from sparse sensors.

## Domain Context

**Architecture.** DeepONet (Lu et al., *Nature Machine Intelligence* 2021) approximates an operator G as an inner product of two networks:

  G(u)(y) ≈ Σ_k b_k(u(x_1), …, u(x_m)) · t_k(y) + b_0

- The **branch** network encodes the input function u, sampled at m fixed **sensors** x_i.
- The **trunk** network encodes the query coordinate y.
- The trunk outputs t_k(y) act as a learned basis. The branch outputs are input-dependent coefficients.
- The only structural data requirement is that sensor locations are the same for every input function. Output query points can differ between samples and need not lie on a grid.
- In the original study, the "unstacked" variant (one branch net producing all p coefficients) with a bias performed best.
- **POD-DeepONet** (Lu et al., CMAME 2022) replaces the trunk with a POD basis of the training outputs.

**Physics-informed DeepONet** (Wang, Wang & Perdikaris, *Science Advances* 2021) adds PDE residuals, evaluated by automatic differentiation with respect to the trunk input y, as soft penalties. This reduces, and in some settings removes, the need for paired input–output data. Residual weighting and the conditioning of physics losses carry over from PINN practice.

**Interpolation versus generalization.** Two things are easily confused:

- **Spatial interpolation:** querying a trained DeepONet at new coordinates y for an input function drawn from the training distribution. This is usually easy.
- **Operator generalization:** predicting the output for an input function *unlike those seen in training*, e.g. rougher, larger amplitude, or a different family. This is the hard and scientifically important question.

The original paper tested out-of-distribution inputs explicitly. In this skill's own baseline tests (Workflow 5), errors on rougher Gaussian random fields were about 10–20× the in-distribution errors, and *more* sensors did not help.

**Comparison with FNO.** Lu et al. (CMAME 2022) found DeepONet and FNO comparable on 16 benchmarks once practical extensions were used. FNO was more sensitive to input noise and complex geometry, and DeepONet does not require outputs on a uniform grid.

[EXPERT REVIEW NEEDED: relative performance for sharp-interface phase-field operators has not been established in that comparison]

## When to Use This Skill

- Use when outputs must be evaluated at arbitrary coordinates, irregular mesh nodes, or sparse measurement locations.
- Use when inputs are functions observed at fixed sensors: boundary loads, source terms, initial conditions, coefficient fields, process histories.
- Use when many evaluations of a parametric operator are needed after training (design loops, uncertainty propagation, inverse problems).
- Use when a physics-informed variant can reduce data needs because the governing equations are known.
- Use when comparing operator-learning architectures on the same dataset as an FNO or PINN.

## When Not to Use This Skill

- **When inputs cannot be sampled at consistent sensors.** The branch requires a fixed sensor set; re-interpolation adds error.
- **When test inputs lie outside the training function space.** Out-of-distribution inputs can fail by orders of magnitude.
- **For a single forward solve.** A classical solver is faster to set up and validate.
- **When the output has sharp, moving features that a low-dimensional basis cannot represent.** Inspect the basis (POD energy, trunk outputs) first.
- **When training data are too few to cover the input-function variability.**

## Core Concepts

- **Sensors:** The fixed locations x_1…x_m where each input function is sampled. Their density and placement must resolve the input's relevant length scales.
- **Branch/trunk:** The branch maps sensor values to coefficients; the trunk maps query coordinates to basis functions. Their dot product, plus a bias, is the output.
- **Latent basis:** The trunk outputs, or the POD modes. Their expressiveness bounds the attainable accuracy. Check how much output variance they capture.
- **Stacked/unstacked:** p separate branch nets versus one net with p outputs. In DeepXDE, `stacked` is exposed only on the TF1-compat backend.
- **Multiple outputs:** Several output fields (e.g. two displacement components) via DeepXDE's `multi_output_strategy` (`"independent"`, `"split_both"`, `"split_branch"`, `"split_trunk"`).
- **Cartesian-product data:** All query points shared by all input functions, which is efficient and the `TripleCartesianProd` layout. A general `Triple` layout allows per-sample query points.
- **Input-function space:** The distribution of training inputs (e.g. GRF length scale and amplitude, polynomial families). Generalization claims are only meaningful relative to it.
- **Physics-informed loss:** Residuals of the governing PDE at collocation points, differentiated through the trunk input.

## Key Workflows

### Workflow 1: Define the input-function space and sensors

**Inputs:** the physical input (initial condition, source, load, coefficient), its expected length scales, the domain, and the measurement layout.
**Outputs:** a sampling distribution, a sensor set, and a documented generalization target.

```python
# Execution-verified (numpy 2.5.2): periodic Gaussian random fields for inputs; sensors
# are a fixed subset of the grid shared by all samples.
import numpy as np


def grf_1d(n_samples, n, length_scale, rng, L=2 * np.pi):
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    amp = np.exp(-0.5 * (k * length_scale) ** 2)
    coef = (rng.normal(size=(n_samples, len(k))) + 1j * rng.normal(size=(n_samples, len(k)))) * amp
    coef[:, 0] = 0.0
    f = np.fft.irfft(coef, n=n, axis=-1)
    return f / f.std(axis=-1, keepdims=True)


def uniform_sensors(n_grid, m):
    """Indices of m equally spaced sensors on an n_grid periodic grid."""
    return np.linspace(0, n_grid, m, endpoint=False).astype(int)
```

Sensor rules:

- Sensor spacing must resolve the *shortest* input length scale expected at prediction time, not only in training.
- For experimental inputs, place sensors where measurements exist and keep the layout fixed.
- Record the input-function family and parameters (e.g. GRF length scale and amplitude). Generalization is reported relative to them.

### Workflow 2: Build a POD-DeepONet baseline before training deep networks

A linear branch with a POD trunk is fast and deterministic. It sets the floor that a nonlinear DeepONet must beat.

```python
# Execution-verified (numpy 2.5.2). Operator: periodic Allen-Cahn, initial condition ->
# state at T = 1 (eps = 0.05, dt = 0.01). 800 training samples, 24 POD modes:
# in-distribution relative L2 ~0.25 for 8-64 sensors (the linear-branch floor).
import numpy as np


class PODDeepONet:
    """Trunk = POD basis of training outputs; branch = ridge regression from sensor values
    to POD coefficients (closed form)."""

    def __init__(self, n_modes, ridge=1e-6):
        self.n_modes, self.ridge = n_modes, ridge

    def fit(self, sensors, outputs):
        self.mean_ = outputs.mean(0)
        _, S, Vt = np.linalg.svd(outputs - self.mean_, full_matrices=False)
        self.basis_ = Vt[: self.n_modes]
        coef = (outputs - self.mean_) @ self.basis_.T
        X = np.c_[sensors, np.ones(len(sensors))]
        self.W_ = np.linalg.solve(X.T @ X + self.ridge * np.eye(X.shape[1]), X.T @ coef)
        self.energy_ = float((S[: self.n_modes] ** 2).sum() / (S ** 2).sum())
        return self

    def predict(self, sensors):
        return self.mean_ + (np.c_[sensors, np.ones(len(sensors))] @ self.W_) @ self.basis_
```

- Report the POD energy captured. If it is high but the error stays large, the bottleneck is the *branch* (the coefficients are a nonlinear function of the input), not the basis.
- In the test above the linear branch plateaued at about 25% error, because the Allen–Cahn map thresholds its input. That is the case a nonlinear branch network should fix.

### Workflow 3: Train a DeepONet with DeepXDE

```python
# NOT EXECUTED HERE. Class names and arguments per DeepXDE 1.15.1 source
# (deepxde/nn/pytorch/deeponet.py, deepxde/data/triple.py). Set DDE_BACKEND=pytorch.
import numpy as np
import deepxde as dde

m = 64
idx = np.linspace(0, 256, m, endpoint=False).astype(int)
x_grid = np.linspace(0, 2 * np.pi, 256, endpoint=False)[:, None].astype(np.float32)

data = dde.data.TripleCartesianProd(
    X_train=(a_train[:, idx].astype(np.float32), x_grid), y_train=u_train.astype(np.float32),
    X_test=(a_test[:, idx].astype(np.float32), x_grid), y_test=u_test.astype(np.float32),
)
net = dde.nn.DeepONetCartesianProd(
    [m, 128, 128, 128],      # branch layer sizes (input = m sensor values)
    [1, 128, 128, 128],      # trunk layer sizes (input = query coordinate)
    "tanh", "Glorot normal",
)
model = dde.Model(data, net)
model.compile("adam", lr=1e-3, metrics=["mean l2 relative error"])
losshistory, train_state = model.train(iterations=20000)
```

- For a periodic domain, give the trunk periodic features (e.g. sin x, cos x) instead of raw x. This enforces periodicity by construction.
- For irregular outputs, such as FEM nodes or measurement points, use `dde.data.Triple` with per-sample query points.
- Use `dde.nn.PODDeepONet(pod_basis, layer_sizes_branch, activation, kernel_initializer)` to combine Workflow 2's basis with a nonlinear branch.

### Workflow 4: Physics-informed DeepONet

```python
# NOT EXECUTED HERE (illustrative pattern). DeepXDE provides PDEOperatorCartesianProd(pde,
# function_space, evaluation_points, num_function, ...) with function spaces such as
# dde.data.GRF(length_scale=...). The pde callable returns residuals from derivatives taken
# with respect to the trunk input.
import deepxde as dde

geom = dde.geometry.Interval(0, 1)


def pde(x, u, f_sensor_values):
    # Example: steady diffusion -D u'' = f, with D a known diffusivity.
    D = 1.0e-1
    u_xx = dde.grad.hessian(u, x)
    return -D * u_xx - f_sensor_values

# Build the PDE dataset and operator data per the DeepXDE operator-learning examples;
# keep separate track of residual, boundary and any data losses.
```

- Hold out paired solver data even when training physics-only, so that accuracy is measured rather than inferred from residuals.
- Residual weighting, collocation density, and boundary enforcement follow the PINN practice in [pinns-scientific-ml](../pinns-scientific-ml/SKILL.md).

### Workflow 5: Test generalization and sensor-density sensitivity

```python
# Execution-verified (numpy 2.5.2). Same Allen-Cahn operator; training GRFs with length
# scale 0.5; test on held-out GRFs with length scale 0.5 (in-distribution) and 0.2 (rougher).
# POD-DeepONet results: in-distribution rel-L2 0.25-0.27; rougher-input rel-L2 2.2 (m=8),
# 3.1 (m=16), 4.4 (m=32), 5.5 (m=64) -> more sensors did not help out of distribution.
import numpy as np


def relative_l2(pred, ref):
    return np.linalg.norm(pred - ref, axis=-1) / np.linalg.norm(ref, axis=-1)


def generalization_table(model_factory, a_tr, u_tr, test_sets, sensor_counts, n_grid):
    """test_sets: dict name -> (a_test, u_test). Returns rows of mean relative L2."""
    rows = []
    for m in sensor_counts:
        idx = np.linspace(0, n_grid, m, endpoint=False).astype(int)
        model = model_factory().fit(a_tr[:, idx], u_tr)
        row = {"sensors": m}
        for name, (a_te, u_te) in test_sets.items():
            row[name] = float(relative_l2(model.predict(a_te[:, idx]), u_te).mean())
        rows.append(row)
    return rows
```

Protocol:

1. Define at least three test families:
   - in-distribution;
   - shifted parameters (amplitude, length scale);
   - a different function family (e.g. step-like inputs).
2. Report error distributions per family and per sensor count.
3. If out-of-distribution error is large, report the model's validity domain rather than an average error.
4. **Uncertainty:** train an ensemble over seeds and data subsamples, and report the spread. Calibrate it against held-out solver results; spread alone is not calibrated uncertainty.

### Workflow 6: Applications and cost accounting

| Application | Input function (branch) | Query (trunk) | Notes |
|---|---|---|---|
| Diffusion | source term or initial concentration at sensors | (x, t) | Check mass conservation on predictions |
| Phase-field | initial order-parameter field | (x, t) or (x) at fixed T | Sharp interfaces need a rich basis; score with microstructure metrics |
| Continuum mechanics | boundary traction or body-force history | FEM node coordinates | Irregular meshes fit naturally; check equilibrium residuals |

For each application, report:

- training-data generation cost (solver runs × wall-clock);
- training cost;
- inference cost per query batch;
- the break-even number of evaluations against the classical solver.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Interpolation mistaken for generalization | Excellent errors only for training-like inputs | Test inputs drawn from the training function space | Per-family OOD error tables | Report validity domain; broaden training inputs |
| Under-resolved sensors | Errors rise for rougher inputs | Sensor spacing coarser than input length scale | Sensor-count sweep with rough test inputs | Densify sensors; restrict input space |
| Basis bottleneck | Error floor despite more data | Trunk/POD basis cannot represent outputs | POD energy; error vs number of modes | More modes; richer trunk; localized bases |
| Linear-branch floor | Plateau around a fixed error | Coefficients depend nonlinearly on input | Compare linear POD baseline with nonlinear branch | Nonlinear branch network |
| Periodicity violated | Seam errors at domain boundary | Raw coordinates fed to trunk on a periodic domain | Error map near boundary | Periodic trunk features |
| Physics loss imbalance | Residuals small, solution wrong | PDE loss dominates data/boundary terms | Track loss components; held-out paired data | Reweight losses; nondimensionalize |
| Leakage | Test error too good | Same trajectory or input function in train and test | Audit split by input function | Split by input function / simulation |
| Uncalibrated ensemble | Spread does not cover errors | Ensemble members share bias | Coverage of held-out errors | Calibrate; report as heuristic |
| Backend mismatch | DeepONet class missing | JAX backend or old DeepXDE API (OpNN) | Check backend and version | Use PyTorch/TF backend; current class names |

## Best Practices

- Write down the input-function space and evaluate out-of-distribution families explicitly.
- Fit a POD-DeepONet (linear branch) baseline first. It separates basis limitations from branch nonlinearity.
- Choose sensor density from the roughest expected input, not from the training inputs.
- Split data by input function or simulation, never by query points of the same sample.
- Check physics on predictions: conservation, equilibrium, energy decay, bounds.
- Compare against FNO, a PINN, and a classical solver on identical splits, with full cost accounting.
- Report ensemble spread as uncertainty only after calibrating it against held-out solver results.
- Pin the DeepXDE version and backend. The original deeponet code needs DeepXDE 0.11.2-era names.

## Integration with Other Skills

- **[fourier-neural-operator](../fourier-neural-operator/SKILL.md):** The grid-based operator alternative. Compare on identical datasets; DeepONet handles irregular queries, FNO exploits uniform grids.
- **[pinns-scientific-ml](../pinns-scientific-ml/SKILL.md):** Physics-informed loss construction and balancing for physics-informed DeepONets.
- **[phase-field-workflow](../../phase-field-microstructure/phase-field-workflow/SKILL.md):** Reference phase-field solvers and observables for training data.
- **[neural-microstructure-validation](../../phase-field-microstructure/neural-microstructure-validation/SKILL.md):** Microstructure-level metrics for operator surrogates of phase-field evolution.
- **[fem-multiphysics](../../continuum-modeling/fem-multiphysics/SKILL.md):** FEM data generation for continuum-mechanics and diffusion operators on irregular meshes.
- **[gaussian-process-materials](../../surrogate-active-learning/gaussian-process-materials/SKILL.md):** GP surrogates as calibrated baselines for low-dimensional parametric problems.
- **[surrogate-validation](../../surrogate-active-learning/surrogate-validation/SKILL.md):** Split design, calibration, and applicability-domain checks.

## Key References

1. Lu, L., Jin, P., Pang, G., Zhang, Z., & Karniadakis, G. E. (2021). *Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators.* Nature Machine Intelligence, 3, 218-229. https://doi.org/10.1038/s42256-021-00302-5
2. Wang, S., Wang, H., & Perdikaris, P. (2021). *Learning the solution operator of parametric partial differential equations with physics-informed DeepONets.* Science Advances, 7, eabi8605. https://doi.org/10.1126/sciadv.abi8605
3. Lu, L., Meng, X., Cai, S., Mao, Z., Goswami, S., Zhang, Z., & Karniadakis, G. E. (2022). *A comprehensive and fair comparison of two neural operators (with practical extensions) based on FAIR data.* Computer Methods in Applied Mechanics and Engineering, 393, 114778. https://doi.org/10.1016/j.cma.2022.114778
4. Lu, L., Meng, X., Mao, Z., & Karniadakis, G. E. (2021). *DeepXDE: A Deep Learning Library for Solving Differential Equations.* SIAM Review, 63, 208-228. https://doi.org/10.1137/19M1274067
5. Lu, L. *DeepONet original implementation.* GitHub. https://github.com/lululxvi/deeponet
6. Kovachki, N., et al. (2023). *Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs.* Journal of Machine Learning Research, 24(89), 1-97. https://www.jmlr.org/papers/v24/21-1524.html
