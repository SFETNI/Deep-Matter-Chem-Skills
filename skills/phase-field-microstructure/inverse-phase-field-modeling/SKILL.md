---
name: inverse-phase-field-modeling
domain: phase-field-microstructure
maturity: draft
tools:
  - numpy
  - scipy
  - JAX
  - PyTorch
  - MOOSE
tested_versions:
  # Execution-verified: forward simulation, area-rate fitting, profile-likelihood ridge and
  # Metropolis posterior (Workflows 1-4) ran with these versions (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
  # Differentiable/adjoint frameworks (JAX, PyTorch, MOOSE) are described, not executed here.
  JAX: "unknown"
requires_gpu: false
estimated_runtime: hours-to-days
---

# Inverse Phase-Field Modeling

## Description

This skill covers inferring phase-field parameters from observed microstructure evolution. Parameters include mobility, gradient-energy coefficients, interfacial energy, free-energy coefficients, and diffusivity. The skill covers:

- forward versus inverse formulations and nondimensionalization;
- structural and practical identifiability;
- sparse, noisy, and irregular observations;
- PINN-based inversion, differentiable simulation, and adjoint optimization;
- Bayesian calibration, parameter correlations, regularization, and sensitivity analysis;
- uncertainty quantification and independent validation.

Invoke it whenever phase-field parameters are calibrated against experiments or higher-fidelity simulations, or when a parameter-recovery claim must be audited.

## Domain Context

**What can and cannot be recovered.** A forward phase-field model maps parameters θ (mobility L, gradient coefficient κ, barrier height W, free-energy coefficients, diffusivity) and an initial state to an evolving field. The inverse problem asks which θ explain observed evolution. The main scientific risk is **non-identifiability**: different parameter sets produce the same observable.

- **Combinations, not individuals.** Physics often fixes combinations, not individual parameters. For curvature-driven Allen–Cahn motion with f = W φ²(1−φ)², the sharp-interface velocity is proportional to L·κ·(curvature). Interface shrinkage therefore constrains L·κ only.
- **Width as a second constraint.** Interface *width* scales with √(κ/W) and constrains a second combination, but only if it is physically resolved in the data. In experiments it often is not, because the diffuse width is a numerical choice.
- **Observation chooses identifiability.** Separating L from κ needs an additional, independent observable, e.g. driven-interface velocity, an equilibrium profile, or an independent interfacial-energy measurement.

This skill's tests demonstrate the first point directly (Workflow 3).

**Correlated constitutive parameters.** Zhao, Braatz & Bazant (*J. Comput. Phys.* 2021) discuss correlation between inferred free energy and kinetic or diffusivity parameters when inverting pattern formation from images. Their earlier PRL (2020) extracted free energy, diffusivity, and kinetic prefactors from a few images by PDE-constrained optimization.

**PINN-based inversion.** Zhao et al. (*Neural Networks* 2025) apply data- and physics-driven PINN modules to inverse problems including anisotropic phase-field parameters. Per its abstract, it uses synthetic simulation data; the full text was not accessed for this skill.

**Differentiable phase-field codes.** JAX-PF (Hu et al., *Comput. Phys. Commun.*) enables gradient-based calibration without hand-derived adjoints.

**Low loss is not correct parameters.** Non-identifiable directions give flat loss valleys, so the optimizer returns *a* point on the valley. Claims require:

- identifiability analysis (profile likelihood or posterior correlation);
- uncertainty intervals;
- prediction of an *independent* experiment not used in calibration.

[EXPERT REVIEW NEEDED: mapping of fitted phase-field parameters to physical interface mobility and energy depends on the specific model's thin-interface analysis]

## When to Use This Skill

- Use when calibrating mobility, gradient-energy, interfacial-energy, free-energy, or diffusivity parameters against time-resolved microstructure data (in-situ imaging, serial sections, X-ray video) or high-fidelity simulations.
- Use when deciding *which observables* must be measured to make a parameter identifiable.
- Use when quantifying parameter uncertainty and propagating it to predictions.
- Use when auditing a published or internal parameter-recovery claim.
- Use when choosing between PINN inversion, differentiable simulation, adjoints, and surrogate-based Bayesian calibration.

## When Not to Use This Skill

- **When the forward model is structurally wrong.** Missing anisotropy, elasticity, or solute drag cannot be fixed by tuning parameters; the fitted values absorb model error.
- **When data contain no information on the parameter.** Use identifiability analysis to say so rather than reporting a fitted value.
- **When thermodynamic parameters can be taken from assessed CALPHAD data.** Calibrate kinetics only, and use the coupling skill for thermodynamics.
- **When only a final snapshot is available for kinetic parameters.** Timescale parameters need time-resolved observations or a known time.

## Core Concepts

- **Forward map:** θ ↦ simulated observables y(θ). It must be converged in space and time *before* inversion; discretization error otherwise biases θ.
- **Observables:** The quantities actually compared, such as grain areas, interface positions, phase fractions, structure factors, or full fields. Their choice determines identifiability.
- **Structural identifiability:** Whether θ is unique given perfect, noise-free data of the chosen observables. Example: only L·κ from isotropic shrinkage.
- **Practical identifiability:** Whether θ is constrained given finite, noisy data. Assess it with profile likelihoods (Raue et al. 2009) or posterior widths.
- **Nondimensionalization:** Rewriting the model in dimensionless groups reveals which combinations the data can constrain, and conditions the optimization.
- **PINN inversion:** Parameters as trainable variables in a physics-informed network that fits data and the PDE residual jointly.
- **Differentiable simulation / adjoint:** Gradients of a misfit through the numerical solver, by automatic differentiation or adjoint equations. This is exact for the discretized model.
- **Bayesian calibration:** A posterior over θ (and possibly model discrepancy; Kennedy & O'Hagan 2001), usually with surrogates when forward runs are expensive.
- **Regularization and priors:** Bounds, log-parameterization, and physically motivated priors that stabilize ill-posed inversions. They must be reported, because they shape results.

## Key Workflows

### Workflow 1: Synthetic parameter recovery before touching real data

**Purpose:** prove the inversion pipeline recovers known parameters with the planned observables, noise, and sampling.

```python
# Execution-verified (numpy 2.5.2): explicit 2D Allen-Cahn shrinking circle (96^2, dx = 1,
# R0 = 30, L = 1, kappa = 2, W = 1) -> fitted L*kappa = 1.953 +/- 0.008 (true 2.0). The
# ~2% bias is the finite-width/discretization offset of the forward model itself.
import numpy as np


def simulate_ac_circle(L, kappa, W, n=96, dx=1.0, R0=30.0, t_end=150.0, n_save=16):
    """phi_t = L (kappa lap(phi) - W f'(phi)), f = phi^2 (1-phi)^2, periodic, explicit."""
    dt = min(0.2 * dx**2 / (4 * L * kappa), 0.2 / (2 * L * W))
    y, x = (np.mgrid[0:n, 0:n] + 0.5) * dx
    r = np.hypot(x - n * dx / 2, y - n * dx / 2)
    phi = 0.5 * (1 - np.tanh((r - R0) / np.sqrt(2 * kappa / W)))
    n_steps = int(round(t_end / dt))
    every = max(1, n_steps // (n_save - 1))
    times, areas = [], []
    for k in range(n_steps + 1):
        if k % every == 0:
            times.append(k * dt)
            areas.append(float((phi > 0.5).sum() * dx * dx))
        lap = (np.roll(phi, 1, 0) + np.roll(phi, -1, 0) + np.roll(phi, 1, 1) + np.roll(phi, -1, 1) - 4 * phi) / dx**2
        phi = phi + dt * L * (kappa * lap - W * 2 * phi * (1 - phi) * (1 - 2 * phi))
    return np.array(times), np.array(areas)


def fit_area_rate(times, areas, a_min=50.0):
    """A(t) = A0 - 2 pi (L kappa)_eff t; returns the identifiable product and its std error."""
    m = areas > a_min
    X = np.c_[np.ones(m.sum()), times[m]]
    coef, *_ = np.linalg.lstsq(X, areas[m], rcond=None)
    s2 = float(np.sum((X @ coef - areas[m]) ** 2) / max(1, m.sum() - 2))
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(-coef[1] / (2 * np.pi)), float(np.sqrt(cov[1, 1]) / (2 * np.pi))
```

Protocol:

1. Choose true parameters and generate data with the converged forward model.
2. Degrade the data like the experiment: noise, temporal sparsity, spatial blur, missing regions, unknown initial condition.
3. Invert and compare with the truth, reporting bias and interval coverage.
4. If recovery fails here, it will fail on real data. Change the observables, not the optimizer.

### Workflow 2: Nondimensionalize and list identifiable combinations

1. Write the model in dimensionless form. For Allen–Cahn: length unit ℓ, time unit 1/(L W), and the groups κ/(W ℓ²) and observation-specific ratios.
2. For each observable, write which group it depends on. Shrinkage gives L·κ; equilibrium interface profile gives κ/W; driven velocity gives L × driving force; equilibrium compositions give free-energy differences.
3. Fix or prior-constrain every combination the data cannot inform, and state this explicitly.
4. Fit in log-parameters, so positivity is automatic and scales are balanced.

### Workflow 3: Profile likelihood and identifiability diagnostics

```python
# Execution-verified (numpy 2.5.2): with noisy areas from Workflow 1, grid points within
# 2 log-likelihood units of the minimum span L = 0.70-1.40 while L*kappa stays at 1.96:
# a flat ridge, so only the product is identified.
import numpy as np


def profile_ridge(times, areas_obs, A0, L_grid, k_grid, sigma_obs):
    """Negative log-likelihood of A = A0 - 2 pi L kappa t over an (L, kappa) grid."""
    nll = np.zeros((len(L_grid), len(k_grid)))
    for i, L in enumerate(L_grid):
        for j, kap in enumerate(k_grid):
            model = np.clip(A0 - 2 * np.pi * L * kap * times, 0, None)
            nll[i, j] = 0.5 * np.sum(((model - areas_obs) / sigma_obs) ** 2)
    return nll
```

Diagnostics for real problems:

- **Profile likelihood per parameter:** fix one parameter on a grid, optimize the others, and plot the minimized misfit. Flat profiles mean non-identifiable; bounded profiles give confidence intervals (Raue et al. 2009).
- **Posterior correlation matrix:** near-±1 correlations reveal combinations.
- **Fisher information / sensitivity matrix:** a near-singular J^T J flags unidentifiable directions.
- **Report the identifiable combinations** with intervals. Report individual parameters only if their profiles are bounded.

### Workflow 4: Bayesian calibration with uncertainty

```python
# Execution-verified (numpy 2.5.2): random-walk Metropolis on log(L*kappa) with Gaussian
# noise (sigma = 15 area units) -> posterior median 1.966, 95% interval [1.954, 1.978].
# The interval reflects noise only, not the ~2% forward-model bias seen in Workflow 1.
import numpy as np


def metropolis(log_post, x0, step, n, rng):
    x = np.asarray(x0, float)
    lp = log_post(x)
    chain, acc = [], 0
    for _ in range(n):
        prop = x + step * rng.normal(size=x.shape)
        lpp = log_post(prop)
        if np.log(rng.uniform()) < lpp - lp:
            x, lp, acc = prop, lpp, acc + 1
        chain.append(x.copy())
    return np.array(chain), acc / n
```

Practice:

- **Surrogates for expensive forward models:** build a Gaussian-process surrogate of the observables over θ, validate it, then sample the posterior.
- **Model discrepancy:** include a discrepancy term (Kennedy & O'Hagan 2001) or a stated forward-model bias. Otherwise posteriors are overconfident, as in the example above, where the noise-only interval excludes the true value.
- **Diagnostics:** report priors, likelihood, noise model, convergence diagnostics (multiple chains, effective sample size), and posterior correlations.
- **Propagation:** propagate the posterior to predictions, e.g. grain-size distribution at a later time.

### Workflow 5: Gradient-based inversion (PINN, differentiable simulation, adjoint)

| Approach | Gradient source | Strengths | Risks |
|---|---|---|---|
| PINN inversion | autodiff through a network that also fits the field | mesh-free; handles sparse scattered data | loss balancing; network error mixes with parameter error |
| Differentiable simulation (e.g. JAX-based solver) | autodiff through the discretized solver | exact gradients of the discrete model; reuse of validated solver | memory for long rollouts (checkpointing); stiffness |
| Adjoint method | adjoint PDE solve | memory-efficient; standard for PDE-constrained optimization | derivation effort; consistency of discrete adjoint |
| Surrogate + Bayesian | samples of the forward model | full uncertainty | surrogate error; curse of dimensionality |

For PINN inversion, see [pinns-mpf-workflow](../pinns-mpf-workflow/SKILL.md) for multiphase residuals and loss handling. For learned forward models (PINN-Phase-style integrators, operators), the inverse result inherits the surrogate's error, so validate the surrogate in the relevant parameter range first.

### Workflow 6: Independent validation

1. Hold out at least one experiment or condition that was not used for calibration, e.g. a different temperature, initial microstructure, or driving force.
2. Predict it with the posterior and compare with [neural-microstructure-validation](../neural-microstructure-validation/SKILL.md)-style metrics (areas, extinction times, interface positions).
3. Fail the calibration if the held-out prediction is outside the posterior predictive interval. Revisit the model form before re-tuning.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Non-identifiable parameters reported | Precise-looking values that change with initial guess | Data constrain only combinations (e.g. L·κ) | Profile likelihood; posterior correlations | Report combinations; add observables; fix by priors explicitly |
| Low loss taken as correctness | Good fit, wrong independent prediction | Flat valleys; model error absorbed | Held-out experiment | Validate on independent data; include discrepancy |
| Forward-model bias | Recovered parameters offset from synthetic truth | Unconverged mesh, interface width, time step | Synthetic recovery at several resolutions | Converge forward model; quantify bias |
| Overconfident posterior | Intervals exclude truth in synthetic tests | Noise-only likelihood; no discrepancy | Coverage test on synthetic data | Discrepancy term; inflate noise model |
| Thermodynamic–kinetic correlation | Free energy and mobility trade off | Kinetic data only | Joint posterior correlation | Add equilibrium/thermodynamic data or CALPHAD priors |
| Unknown initial condition | Parameter bias depending on start frame | Initial microstructure not measured exactly | Infer IC jointly or test sensitivity | Treat IC as uncertain input; use later frames |
| Ill-conditioned optimization | Oscillating or stalled optimizer | Parameters span orders of magnitude | Condition number of J^T J | Log-parameters; nondimensionalization |
| PINN loss imbalance | Fitted field good, parameter wrong | Residual weight too low or too high | Track loss terms; synthetic recovery | Rebalance; differentiable solver comparison |
| Surrogate error masquerading as posterior | Posterior shifts when surrogate retrained | Surrogate inaccurate in high-probability region | Validate surrogate on posterior samples | Refine surrogate adaptively |

## Best Practices

- Run synthetic recovery with realistic noise and sparsity before using real data.
- Nondimensionalize, and state which parameter combinations each observable constrains.
- Report profile likelihoods or posterior correlations, never point estimates alone.
- Converge the forward model and quantify its bias. Include model discrepancy in the likelihood.
- Use log-parameters and report priors and bounds.
- Validate on an independent experiment or condition not used in calibration.
- Prefer assessed CALPHAD thermodynamics and calibrate kinetics separately where possible.
- Version data, forward-model settings, priors, chains, and surrogate checkpoints together.

## Integration with Other Skills

- **[phase-field-workflow](../phase-field-workflow/SKILL.md):** The forward models, convergence practice, and observables that inversion depends on.
- **[pinns-mpf-workflow](../pinns-mpf-workflow/SKILL.md):** Multiphase-field PINN residuals usable for PINN-based parameter inversion.
- **[pinn-phase-neural-integrator](../pinn-phase-neural-integrator/SKILL.md):** Learned integrators as fast forward models; their error must be bounded before use in inversion.
- **[neural-microstructure-validation](../neural-microstructure-validation/SKILL.md):** Metrics and protocols for comparing calibrated predictions with held-out observations.
- **[calphad-phase-field-coupling](../calphad-phase-field-coupling/SKILL.md):** Supplies thermodynamic functions so inversion can focus on kinetic parameters.
- **[gaussian-process-materials](../../surrogate-active-learning/gaussian-process-materials/SKILL.md):** GP surrogates for expensive forward models in Bayesian calibration.
- **[bayesian-optimization](../../surrogate-active-learning/bayesian-optimization/SKILL.md):** Sample-efficient search when gradients are unavailable.
- **[pinns-scientific-ml](../../scientific-ml/pinns-scientific-ml/SKILL.md):** General inverse-PINN practice and identifiability caveats.

## Key References

1. Zhao, B. R., Sun, D. K., Wu, H., Qin, C. J., & Fei, Q. G. (2025). *Physics-informed neural networks for solving inverse problems in phase field models.* Neural Networks, 190, 107665. https://doi.org/10.1016/j.neunet.2025.107665
2. Zhao, H., Storey, B. D., Braatz, R. D., & Bazant, M. Z. (2020). *Learning the Physics of Pattern Formation from Images.* Physical Review Letters, 124, 060201. https://doi.org/10.1103/PhysRevLett.124.060201
3. Zhao, H., Braatz, R. D., & Bazant, M. Z. (2021). *Image inversion and uncertainty quantification for constitutive laws of pattern formation.* Journal of Computational Physics, 436, 110279. https://doi.org/10.1016/j.jcp.2021.110279
4. Wang, Z., Huan, X., & Garikipati, K. (2019). *Variational system identification of the partial differential equations governing the physics of pattern-formation: Inference under varying fidelity and noise.* Computer Methods in Applied Mechanics and Engineering, 356, 44-74. https://doi.org/10.1016/j.cma.2019.07.007
5. Hu, F., Guo, J., Niezgoda, S., Liu, W. K., & Cao, J. (2027). *Efficient GPU-computing simulation platform JAX-PF for differentiable phase field model.* Computer Physics Communications, 332, 110523. https://doi.org/10.1016/j.cpc.2026.110523
6. Kennedy, M. C., & O'Hagan, A. (2001). *Bayesian Calibration of Computer Models.* Journal of the Royal Statistical Society: Series B, 63, 425-464. https://doi.org/10.1111/1467-9868.00294
7. Raue, A., et al. (2009). *Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood.* Bioinformatics, 25, 1923-1929. https://doi.org/10.1093/bioinformatics/btp358
8. Honarmandi, P., & Arróyave, R. (2020). *Uncertainty Quantification and Propagation in Computational Materials Science and Simulation-Assisted Materials Design.* Integrating Materials and Manufacturing Innovation, 9, 103-143. https://doi.org/10.1007/s40192-020-00168-2
