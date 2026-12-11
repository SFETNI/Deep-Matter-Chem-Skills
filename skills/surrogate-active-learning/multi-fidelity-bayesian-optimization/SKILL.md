---
name: multi-fidelity-bayesian-optimization
domain: surrogate-active-learning
maturity: draft
tools:
  - BoTorch
  - GPyTorch
  - numpy
  - scipy
tested_versions:
  # Documented, not execution-verified here: BoTorch 0.18.1 (Python >=3.11, torch >=2.4,
  # gpytorch >=1.15.2). SingleTaskMultiFidelityGP takes data_fidelities (data_fidelity was
  # removed in 0.12.0).
  BoTorch: "unknown"
  # Execution-verified: GP and autoregressive co-kriging, fidelity informativeness, discount
  # metric and negative-transfer test (Workflows 1-3) ran with these versions (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
requires_gpu: false
estimated_runtime: hours-to-weeks
---

# Multi-Fidelity Bayesian Optimization

## Description

This skill covers multi-fidelity Bayesian optimization (MFBO) for materials discovery, where information sources differ in cost and accuracy: empirical descriptors, ML predictions, DFT, experiments, coarse and refined simulations. It includes:

- fidelity hierarchies and checking correlation and informativeness between fidelities;
- autoregressive co-kriging and BoTorch multi-fidelity Gaussian processes;
- cost-aware acquisition and fidelity selection;
- calibration between computational methods and uncertainty propagation;
- negative transfer;
- exploration and exploitation, multiobjective and budget constraints, adaptive stopping;
- benchmarking against single-fidelity BO.

Invoke it before spending a budget on cheap proxies of an expensive objective. It complements the general [bayesian-optimization](../bayesian-optimization/SKILL.md) skill with the methodology for deciding whether and how multi-fidelity helps.

## Domain Context

**The bet behind MFBO.** MFBO spends part of a budget on cheap, lower-accuracy evaluations to learn where the expensive, high-fidelity (HF) objective is good. It pays off only if:

1. the low-fidelity (LF) source is substantially cheaper;
2. the LF source is informative about the HF objective, i.e. correlated in the region that matters;
3. the surrogate can learn the LF–HF relationship from the data available.

**Evidence from the literature.** Sabanza-Gil et al. (*Nature Computational Science* 2025; arXiv v3 consulted) benchmarked MFBO against single-fidelity BO on synthetic and materials/molecular problems.

- **Two key quantities:**
  - cost ratio ρ = LF cost / HF cost;
  - informativeness, the R² of a linear fit of LF against HF on sampled points.
- **Favourable cases** (ρ ≈ 0.1 or below, R² > 0.8–0.9) gave positive "discount", meaning less cost to reach a target regret.
- **Unfavourable cases** (ρ = 0.5, low R²) and uncorrelated LF sources gave *negative* discount: MFBO was worse than single-fidelity BO.
- **Budget dependence:** the MF advantage depended on budget and could vanish at small or long budgets.
- **Practical guidance:** consider MFBO when the LF source is both cheap and informative (their flowchart uses roughly ρ < 0.1 and R² > 0.8), and fall back to single-fidelity BO otherwise.
- **Their caveats:** informativeness is hard to know a priori, R² captures only linear relations, and cost definitions are user-dependent.

**Modelling.** The classical autoregressive model (Kennedy & O'Hagan 2000; recursive form by Le Gratiet & Garnier 2014) writes f_H(x) = ρ f_L(x) + δ(x), with independent GPs for f_L and δ. BoTorch's `SingleTaskMultiFidelityGP` instead treats fidelity as an input dimension with a structured kernel (the downsampling kernel of Wu et al. 2019). Multi-task GPs are another option.

[EXPERT REVIEW NEEDED: the choice among autoregressive, fidelity-kernel and multi-task surrogates for discrete materials fidelities (e.g. PBE vs HSE vs experiment) is problem-dependent]

**Materials fidelity hierarchies:**

- empirical descriptors → ML property predictions → DFT (PBE) → hybrid DFT → experiment;
- universal ML potential relaxation/energy → DFT single point → converged DFT;
- coarse phase-field (low resolution, short time) → refined simulation;
- reduced-order mechanical model → high-resolution FEM.

In each case the LF–HF relationship can be nonlinear, chemistry-dependent, or biased in exactly the region of interest, such as band gaps near a target or stability near the hull.

## When to Use This Skill

- Use when an expensive objective (experiment, hybrid DFT, converged simulation) has one or more cheaper proxies with plausible correlation.
- Use when deciding whether a cheap proxy is worth using at all, by measuring cost ratio and informativeness.
- Use when allocating a fixed budget across fidelities, including experimental constraints.
- Use when benchmarking an MF campaign against single-fidelity BO fairly.
- Use when fusing heterogeneous data sources (computed and measured) into one surrogate.

## When Not to Use This Skill

- **When the cheap source is not much cheaper** (ρ around 0.5 or higher). Gains are unlikely and can be negative.
- **When the cheap source is weakly or nonlinearly related to HF in the region of interest.** Negative transfer is likely.
- **When the budget allows enough HF evaluations for single-fidelity BO.** The added modelling complexity is not worth it.
- **When fidelities measure different quantities** (e.g. computed formation energy versus synthesis yield) without a defensible mapping.
- **When only a handful of HF points will ever exist.** The LF–HF relation cannot be validated.

## Core Concepts

- **Fidelity:** An information source with its own cost, noise, and bias relative to the target (HF) quantity. The HF objective defines success.
- **Cost ratio ρ:** LF cost / HF cost. Include all costs: queueing, setup, synthesis, and characterization.
- **Informativeness:** The LF–HF correlation (e.g. R² of a linear fit on paired points). Measure it on a pilot set, ideally near promising regions.
- **Autoregressive co-kriging:** f_H = ρ f_L + δ. Few HF points leave ρ weakly identified, so inspect its profile likelihood.
- **Fidelity kernel:** A kernel over (x, fidelity), such as BoTorch's downsampling kernel, letting the GP share information across fidelities.
- **Cost-aware acquisition:** Value of information divided by cost, e.g. multi-fidelity knowledge gradient or max-value entropy search with `InverseCostWeightedUtility`. Recommendations are made at the target fidelity.
- **Negative transfer:** When adding LF data makes HF predictions or optimization worse. Detect it by comparison with single-fidelity baselines.
- **Discount:** The relative reduction in HF-equivalent cost to reach a regret target versus single-fidelity BO (Sabanza-Gil et al.). It is −1 when MF never reaches the target.
- **Fidelity allocation:** The fraction of queries spent per fidelity. A very low HF fraction can leave the HF optimum unverified.

## Key Workflows

### Workflow 1: Pilot study: cost ratio and informativeness

**Inputs:** a pilot set of candidates evaluated at both fidelities (diverse, including likely-good candidates), and cost records.
**Outputs:** ρ, R², and a decision to use MF or single-fidelity BO.

```python
# Execution-verified (numpy 2.5.2): Forrester benchmark LF (0.5 f_H + linear) vs HF on 100
# uniform points: R^2 = 0.665 (seed 0) but 0.46-0.73 across seeds 1-5, so a pilot estimate is
# noisy; an unrelated "cheap" function gives R^2 = 0.008.
import numpy as np


def informativeness_r2(y_low, y_high):
    """R^2 of a linear fit of HF on LF at shared points (linear informativeness only)."""
    A = np.c_[y_low, np.ones(len(y_low))]
    coef, *_ = np.linalg.lstsq(A, y_high, rcond=None)
    res = y_high - A @ coef
    return float(1 - res @ res / np.sum((y_high - y_high.mean()) ** 2))


def mf_decision(cost_low, cost_high, r2, rho_max=0.1, r2_min=0.8):
    """Screening rule following the Sabanza-Gil et al. guidance; borderline cases need
    a simulated benchmark (Workflow 3) rather than this rule."""
    rho = cost_low / cost_high
    return {"cost_ratio": rho, "informativeness_r2": r2,
            "recommend": "multi-fidelity" if (rho < rho_max and r2 > r2_min) else "single-fidelity (or benchmark first)"}
```

- A linear R² can understate nonlinear but learnable relationships. In the Forrester example (R² ≈ 0.5–0.7, below the screening rule's 0.8), co-kriging nonetheless helps strongly (Workflow 2). The rule is a conservative screen, not a verdict, so benchmark borderline cases.
- R² from a pilot set is itself uncertain: it varied from 0.46 to 0.73 across random 100-point pilots in the test above. Report it with a bootstrap interval. It can also overstate usefulness if the correlation is driven by regions irrelevant to the optimum. Compute informativeness on a pilot set that includes promising candidates.
- Record the cost definition. Wall-clock, core-hours, and experimental effort give different ρ.

### Workflow 2: Autoregressive co-kriging and negative-transfer check

```python
# Execution-verified (numpy 2.5.2, scipy 1.18.0): Forrester, 11 LF + 4 HF points.
# HF-only GP RMSE 5.62; co-kriging with correlated LF RMSE 0.065 (rho = 2.00, the true
# scaling), 95% interval coverage 0.94; co-kriging with an unrelated LF RMSE 5.59 (no gain)
# and rho driven to the search bound (5.0): a negative-transfer warning sign.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve


class GP:
    """Zero-mean GP after centring; RBF kernel; hyperparameters by marginal likelihood."""

    def __init__(self, noise_floor=1e-6):
        self.noise_floor = noise_floor

    @staticmethod
    def _k(A, B, ls, sf):
        return sf**2 * np.exp(-0.5 * (((A[:, None, :] - B[None, :, :]) / ls) ** 2).sum(-1))

    def _nll(self, logp, X, y):
        ls, sf, sn = np.exp(logp[0]), np.exp(logp[1]), np.exp(logp[2]) + self.noise_floor
        K = self._k(X, X, ls, sf) + sn**2 * np.eye(len(X))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        return 0.5 * y @ cho_solve(c, y) + np.sum(np.log(np.diag(c[0]))) + 0.5 * len(X) * np.log(2 * np.pi)

    def fit(self, X, y, n_restarts=5, rng=None):
        rng = rng or np.random.default_rng(0)
        self.X, self.mu = np.atleast_2d(X), float(np.mean(y))
        yc = y - self.mu
        best = None
        for _ in range(n_restarts):
            p0 = np.log([rng.uniform(0.05, 1.0), np.std(yc) + 1e-6, 0.01 * (np.std(yc) + 1e-6)])
            r = minimize(self._nll, p0, args=(self.X, yc), method="L-BFGS-B",
                         bounds=[(-5, 3), (-6, 6), (-12, 3)])
            if best is None or r.fun < best.fun:
                best = r
        self.ls, self.sf = np.exp(best.x[0]), np.exp(best.x[1])
        self.sn = np.exp(best.x[2]) + self.noise_floor
        self.c = cho_factor(self._k(self.X, self.X, self.ls, self.sf) + self.sn**2 * np.eye(len(self.X)), lower=True)
        self.alpha = cho_solve(self.c, yc)
        return self

    def predict(self, Xs):
        Ks = self._k(np.atleast_2d(Xs), self.X, self.ls, self.sf)
        v = cho_solve(self.c, Ks.T)
        return self.mu + Ks @ self.alpha, np.maximum(self.sf**2 - np.sum(Ks * v.T, axis=1), 1e-12)


class ARCoKriging:
    """f_H(x) = rho f_L(x) + delta(x); rho by profile likelihood of the discrepancy GP."""

    def fit(self, XL, yL, XH, yH, rho_bounds=(-5.0, 5.0), n_grid=41, seed=0):
        self.gl = GP().fit(XL, yL, n_restarts=8, rng=np.random.default_rng(seed))
        mL, _ = self.gl.predict(XH)
        prof = []
        for rho in np.linspace(*rho_bounds, n_grid):
            d = yH - rho * mL
            gd = GP().fit(XH, d, n_restarts=4, rng=np.random.default_rng(seed))
            logp = np.log([gd.ls, gd.sf, max(gd.sn - gd.noise_floor, 1e-12)])
            prof.append((float(rho), float(gd._nll(logp, gd.X, d - gd.mu))))
        self.rho_profile_ = np.array(prof)
        self.rho = float(self.rho_profile_[np.argmin(self.rho_profile_[:, 1]), 0])
        self.gd = GP().fit(XH, yH - self.rho * mL, n_restarts=8, rng=np.random.default_rng(seed))
        return self

    def predict(self, Xs):
        mL, vL = self.gl.predict(Xs)
        md, vd = self.gd.predict(Xs)
        return self.rho * mL + md, self.rho**2 * vL + vd
```

Negative-transfer checklist:

- Compare MF and HF-only surrogates by cross-validation on HF points.
- Inspect the ρ profile. A flat profile, or one pinned at a bound, means the LF–HF link is unsupported.
- Check calibration (interval coverage) of MF predictions on held-out HF data.

### Workflow 3: Benchmark MF against single-fidelity BO before committing

1. Build a simulated campaign from existing data or a cheap emulator with the same ρ and informativeness.
2. Run MF and single-fidelity BO over many seeds (Sabanza-Gil et al. used 20) with identical initial-design budgets.
3. Record the HF-equivalent cost to reach a regret target, and compute the discount:

```python
# Execution-verified (numpy 2.5.2): (100, 55) -> 0.45; MF never reaching the target -> -1.
import numpy as np


def mf_discount(cost_to_target_sf, cost_to_target_mf):
    """Delta = (b_sf - b_mf) / b_sf; -1 if MF never reaches the target."""
    if cost_to_target_mf is None or not np.isfinite(cost_to_target_mf):
        return -1.0
    return float((cost_to_target_sf - cost_to_target_mf) / cost_to_target_sf)
```

4. Proceed with MF only if the discount is reliably positive across seeds, at the budget you actually have.

### Workflow 4: Cost-aware MFBO with BoTorch

```python
# NOT EXECUTED HERE. BoTorch 0.18.1 API, following the official discrete multi-fidelity
# tutorial (fidelity as the last input column; data_fidelities=[index]).
import torch
from botorch.models.gp_regression_fidelity import SingleTaskMultiFidelityGP
from botorch.models.transforms.outcome import Standardize
from botorch.models.cost import AffineFidelityCostModel
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.acquisition import PosteriorMean
from botorch.acquisition.fixed_feature import FixedFeatureAcquisitionFunction
from botorch.acquisition.knowledge_gradient import qMultiFidelityKnowledgeGradient
from botorch.acquisition.utils import project_to_target_fidelity
from botorch.optim.optimize import optimize_acqf, optimize_acqf_mixed
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood

# train_X: (n, 5) double tensor, columns 0-3 design variables in [0, 1], column 4 fidelity;
# train_Y: (n, 1); bounds: (2, 5) tensor of lower/upper bounds including the fidelity column.
d, fid = 5, 4                                  # 4 design variables + fidelity column (index 4)
target = {fid: 1.0}
model = SingleTaskMultiFidelityGP(train_X, train_Y, data_fidelities=[fid],
                                  outcome_transform=Standardize(m=1))
fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
cost_model = AffineFidelityCostModel(fidelity_weights={fid: 1.0}, fixed_cost=0.05)
utility = InverseCostWeightedUtility(cost_model=cost_model)
cur = FixedFeatureAcquisitionFunction(PosteriorMean(model), d=d, columns=[fid], values=[1.0])
_, current_value = optimize_acqf(cur, bounds=bounds[:, :-1], q=1, num_restarts=10, raw_samples=512)
acqf = qMultiFidelityKnowledgeGradient(
    model, num_fantasies=64, current_value=current_value, cost_aware_utility=utility,
    project=lambda X: project_to_target_fidelity(X=X, target_fidelities=target, d=d))
candidates, _ = optimize_acqf_mixed(acqf, bounds=bounds, q=4, num_restarts=5, raw_samples=256,
                                    fixed_features_list=[{fid: 0.25}, {fid: 1.0}])
```

- Encode discrete fidelities as values in [0, 1] with the target at 1.0. Make sure the cost model matches the true cost ratio.
- Final recommendations must be evaluated at the HF level. An LF optimum is not a result.
- The existing bayesian-optimization skill imports `qMultiFidelityMaxValueEntropySearch` from `knowledge_gradient`. The BoTorch class is `qMultiFidelityMaxValueEntropy` in `botorch.acquisition.max_value_entropy_search`.

### Workflow 5: Materials fidelity hierarchies, calibration, and stopping

| Hierarchy | Typical issue | Calibration / check |
|---|---|---|
| ML prediction → DFT | ML error larger near decision threshold (e.g. hull) | Calibrate on DFT results per chemistry; check R² near optimum |
| Universal MLIP → DFT | Systematic energy offsets; chemistry shifts | Linear correction per family; monitor residuals |
| PBE → hybrid DFT → experiment | Nonlinear band-gap relation; experimental noise | Co-kriging with noise model; separate experimental noise |
| Coarse → refined phase-field/FEM | Resolution bias near sharp features | Pilot convergence study; refine near optimum |

**Stopping criteria:**

- HF budget exhausted;
- simple regret (at HF) plateaued over several iterations;
- acquisition value per unit cost below a threshold;
- LF queries no longer changing the HF posterior in the region of interest.

Use the multiobjective and closed-loop practices for several targets or experimental prioritization.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Negative transfer | MF worse than HF-only | LF uninformative in relevant region | CV on HF points; ρ profile; discount < 0 | Drop LF or restrict its domain |
| Cost ratio too high | Little or no saving | LF not much cheaper (ρ ~ 0.5) | Measured costs | Single-fidelity BO |
| Linear R² misleads | Wrong go/no-go decision | Nonlinear or regional correlation | Pilot near optimum; simulated benchmark | Benchmark before committing |
| ρ poorly identified | Unstable predictions, ρ at bounds | Too few HF points | Profile likelihood of ρ | More HF points; informative priors |
| LF optimum reported | Recommended material fails HF check | Recommendations not projected to target fidelity | Evaluate at HF | Always verify at HF |
| Wrong cost model | Over-sampling of "cheap" source | Costs exclude queue/setup/synthesis | Audit realized costs | Update cost model during campaign |
| API mismatch | Errors or wrong behaviour | `data_fidelity` (removed) or wrong class names | Check installed BoTorch version | Use `data_fidelities`; verified class names |
| Experimental noise ignored | Overconfident HF posterior | Measurement noise not modelled | Replicates; residual analysis | Heteroscedastic/noise-aware likelihood |

## Best Practices

- Measure cost ratio and informativeness on a pilot set before choosing MFBO.
- Benchmark MF against single-fidelity BO on a simulated campaign at your real budget.
- Inspect the LF–HF link (ρ profile, residual GP) and check for negative transfer throughout the campaign.
- Recommend and verify only at the target fidelity.
- Include all real costs in the cost model, and update it with realized costs.
- Keep LF and HF data in a versioned ledger with fidelity labels, and never pool them as if equivalent.
- Pin BoTorch and GPyTorch versions; multi-fidelity APIs have changed.

## Integration with Other Skills

- **[bayesian-optimization](../bayesian-optimization/SKILL.md):** General BO practice, acquisition functions and baselines; this skill adds fidelity selection and transfer diagnostics.
- **[gaussian-process-materials](../gaussian-process-materials/SKILL.md):** GP modelling, kernels and multi-fidelity data auditing.
- **[materials-discovery-closed-loop](../materials-discovery-closed-loop/SKILL.md):** Campaign ledgers, evidence tiers and human checkpoints for multi-round discovery.
- **[surrogate-validation](../surrogate-validation/SKILL.md):** Calibration and leakage-safe validation of MF surrogates.
- **[mattersim-workflow](../../ml-interatomic-potentials/mattersim-workflow/SKILL.md):** ML-potential energies as a low-fidelity source for DFT targets.
- **[high-throughput-dft](../../electronic-structure/high-throughput-dft/SKILL.md):** DFT evaluations at the higher fidelity levels.
- **[matbench-discovery-workflow](../../ml-interatomic-potentials/matbench-discovery-workflow/SKILL.md):** Benchmark evidence on how well ML energy models classify stability, informing their use as low-fidelity sources.

## Key References

1. Sabanza-Gil, V., Barbano, R., Pacheco Gutiérrez, D., Luterbacher, J. S., Hernández-Lobato, J. M., Schwaller, P., & Roch, L. (2025). *Best practices for multi-fidelity Bayesian optimization in materials and molecular research.* Nature Computational Science, 5, 572-581. https://doi.org/10.1038/s43588-025-00822-9
2. Kennedy, M. C., & O'Hagan, A. (2000). *Predicting the output from a complex computer code when fast approximations are available.* Biometrika, 87, 1-13. https://doi.org/10.1093/biomet/87.1.1
3. Le Gratiet, L., & Garnier, J. (2014). *Recursive co-kriging model for design of computer experiments with multiple levels of fidelity.* International Journal for Uncertainty Quantification, 4, 365-386. https://doi.org/10.1615/Int.J.UncertaintyQuantification.2014006914
4. Balandat, M., et al. (2020). *BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization.* Advances in Neural Information Processing Systems 33. https://arxiv.org/abs/1910.06403
5. Wu, J., Toscano-Palmerin, S., Frazier, P. I., & Wilson, A. G. (2019). *Practical Multi-fidelity Bayesian Optimization for Hyperparameter Tuning.* Uncertainty in Artificial Intelligence (UAI 2019), PMLR 115, 788-798. https://arxiv.org/abs/1903.04703
6. Peherstorfer, B., Willcox, K., & Gunzburger, M. (2018). *Survey of multifidelity methods in uncertainty propagation, inference, and optimization.* SIAM Review, 60, 550-591. https://doi.org/10.1137/16M1082469
7. Fare, C., Fenner, P., Benatan, M., Varsi, A., & Pyzer-Knapp, E. O. (2022). *A multi-fidelity machine learning approach to high throughput materials screening.* npj Computational Materials, 8, 257. https://doi.org/10.1038/s41524-022-00947-9
8. Chen, C., Zuo, Y., Ye, W., Li, X., & Ong, S. P. (2021). *Learning properties of ordered and disordered materials from multi-fidelity data.* Nature Computational Science, 1, 46-53. https://doi.org/10.1038/s43588-020-00002-x
