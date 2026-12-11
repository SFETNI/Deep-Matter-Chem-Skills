---
name: calphad-phase-field-coupling
domain: phase-field-microstructure
maturity: draft
tools:
  - pycalphad
  - MOOSE
  - FiPy
  - numpy
  - scipy
tested_versions:
  # Documented, not execution-verified here: pycalphad 0.12.0 (Python >=3.11); MOOSE
  # phase_field module KKS/grand-potential objects and python/calphad/free_energy.py
  # (GitHub master documentation sources); FiPy 4.0.3.
  pycalphad: "unknown"
  MOOSE: "unknown"
  # Execution-verified: regular-solution free energies, common tangent and KKS partitioning
  # (Workflows 2-3) ran with these versions (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
requires_gpu: false
estimated_runtime: hours-to-weeks
---

# CALPHAD-Coupled Phase-Field Modeling

## Description

This skill covers the coupling layer between CALPHAD thermodynamics and phase-field models:

- turning assessed Gibbs energies into phase-field free-energy densities;
- chemical potentials and their derivatives for multicomponent alloys;
- phase-specific compositions under local-equilibrium assumptions;
- Kim–Kim–Suzuki (KKS) and grand-potential formulations;
- interpolation functions and the coupling of mobility databases to kinetic coefficients;
- interface-energy calibration and solute partitioning;
- applications to precipitation, solidification, and coarsening;
- thermodynamic-consistency checks, numerical stability, and database validity ranges;
- comparison with equilibrium calculations and experiments.

Invoke it when a phase-field simulation must be thermodynamically quantitative for a real alloy. Use [calphad-workflow](../../thermodynamics-calphad/calphad-workflow/SKILL.md) for CALPHAD itself and [phase-field-workflow](../phase-field-workflow/SKILL.md) for generic phase-field practice.

## Domain Context

**Interface artifacts.** A diffuse interface mixes two phases over a finite width. If the free energy at a point is interpolated using the *same* local composition for both phases, the interface carries an artificial chemical excess energy. That excess scales with interface width and distorts kinetics unless the width is unphysically small.

**KKS formulation** (Kim, Kim & Suzuki, *PRE* 1999). KKS removes this artifact by assigning each point its own phase compositions (c_α, c_β), subject to two conditions:

  c = (1 − h(η)) c_α + h(η) c_β  and  ∂f_α/∂c (c_α) = ∂f_β/∂c (c_β).

The second condition is equal diffusion potential: the phases are in local equilibrium with each other. The interface energy then decouples from the chemical free energy, so interface width can be chosen for numerical convenience within limits.

**Grand-potential formulation** (Plapp, *PRE* 2011; multicomponent with double-obstacle asymptotics by Choudhury & Nestler, *PRE* 2012). This uses the diffusion potential μ as the field variable and the phase grand potentials ω_α(μ) = f_α − μ c_α. It is equivalent in spirit to KKS but solves for μ directly. It requires an invertible c(μ) per phase.

- The MOOSE grand-potential implementation is documented for parabolic, ideal, or dilute free energies.
- It requires a convex free energy with an analytically invertible composition–potential relation.
- In its chemical-potential form, its own documentation notes a small mass loss (below 0.1%) unless an additional concentration variable is used.

**Where CALPHAD enters:**

- Assessed Gibbs energies G^φ(T, x) per phase (J/mol), converted to energy per volume with a molar volume.
- Their composition derivatives, which give diffusion potentials.
- Equilibrium phase boundaries, used to validate the coupled model's homogeneous limits.
- Mobility (MQ/MF) parameters, which give atomic mobilities and hence the phase-field diffusional mobility.

pycalphad builds symbolic Gibbs-energy models from TDB files (`Model(db, comps, phase).GM`) with analytic derivatives. As far as verified for this skill, pycalphad does not evaluate mobility/diffusion models even though TDB mobility keywords are parsed. Kinetic coupling then needs another tool (e.g. kawin, or commercial databases and software).

**Moving CALPHAD into MOOSE.** MOOSE's phase_field module provides `moose/python/calphad/free_energy.py`, which converts a TDB phase description into `DerivativeParsedMaterial` input blocks via pycalphad. Its documentation marks this route as work in progress. There is a sublattice-KKS (SLKKS) example in `modules/phase_field/examples/slkks/`.

**Validity limits.** Assessed databases are reliable inside their assessment ranges of composition, temperature, and phases. Phase-field simulations sample metastable compositions inside interfaces and supersaturated matrices, where extrapolated Gibbs energies may be unphysical. That can produce spurious driving forces or non-convexities. [EXPERT REVIEW NEEDED: database-specific validity of metastable extrapolations used inside diffuse interfaces]

## When to Use This Skill

- Use when phase-field simulations of precipitation, solidification, or coarsening must reproduce real alloy thermodynamics: partitioning, driving forces, equilibrium phase fractions.
- Use when choosing between KKS, grand-potential, and simpler parabolic approximations of CALPHAD free energies.
- Use when importing TDB-based Gibbs energies into MOOSE, FiPy, or a custom solver and checking thermodynamic consistency.
- Use when calibrating interface width and energy independently of bulk thermodynamics.
- Use when validating a coupled model against equilibrium calculations and measured phase evolution.

## When Not to Use This Skill

- **For qualitative morphology studies.** Simple double-well or parabolic free energies suffice there, and full CALPHAD coupling adds cost without benefit.
- **When no assessed database covers the system and range.** Fitting a free energy ad hoc and calling it "CALPHAD" misleads.
- **When kinetics are the main uncertainty and no mobility data exist.** Thermodynamic accuracy will not rescue the predictions.
- **For non-alloy or non-equilibrium-thermodynamics problems**, e.g. purely curvature-driven grain growth.

## Core Concepts

- **Gibbs energy per phase:** G^φ(T, x) from the database in J/mol. Divide by molar volume V_m to get the free-energy density used in phase-field equations, and use a consistent V_m.
- **Diffusion potential:** μ = ∂f/∂c (binary) or the vector of potential differences (multicomponent). It is equal across phases at local equilibrium.
- **Phase compositions:** c_α, c_β, the compositions each phase would have at a point. They are KKS auxiliary variables solved at every point and time.
- **Interpolation function h(η):** Weights phase properties, with h(0) = 0, h(1) = 1, and h′(0) = h′(1) = 0 for stable bulk phases. Common choices are η³(6η² − 15η + 10) and multiphase switching functions.
- **Driving force:** For KKS, f_β(c_β) − f_α(c_α) − μ(c_β − c_α), which vanishes at equilibrium. The Allen–Cahn equation is driven by h′ times this quantity.
- **Common tangent:** Equilibrium compositions with equal diffusion potential *and* equal grand potential. The coupled model's flat-interface equilibrium must reproduce it.
- **Mobility coupling:** From atomic mobilities to the chemical mobility M_c in ∂c/∂t = ∇·(M_c ∇μ). In the dilute or regular limit M_c involves c(1 − c)/RT factors times diffusivity; take the exact form from the kinetic database model.
- **Interface parameters:** Interface energy σ and width ℓ set the gradient and barrier coefficients through the model's equilibrium-profile relations. Chemical contributions must not double-count σ.

## Key Workflows

### Workflow 1: Extract Gibbs energies and derivatives from a TDB with pycalphad

```python
# NOT EXECUTED HERE. API per pycalphad 0.12.0 source (Database, Model, calculate,
# equilibrium, variables). Model properties are SymEngine expressions.
from pycalphad import Database, Model, equilibrium, variables as v

db = Database("AlZn.tdb")                              # an assessed database you are licensed to use
comps = ["AL", "ZN", "VA"]
fcc = Model(db, comps, "FCC_A1")
GM = fcc.GM                                             # molar Gibbs energy, J/mol (symbolic)
dGM_dy = GM.diff(v.Y("FCC_A1", 0, "ZN"))                # derivative w.r.t. a site fraction

eq = equilibrium(db, comps, ["FCC_A1", "HCP_A3", "LIQUID"],
                 {v.X("ZN"): (0.0, 1.0, 0.01), v.T: 600, v.P: 101325, v.N: 1})
mu_zn = eq.MU.sel(component="ZN")                       # equilibrium chemical potentials
```

- Site fractions differ from mole fractions in sublattice models. Convert explicitly, or use sublattice-aware KKS (MOOSE SLKKS).
- Tabulate G and ∂G/∂c on a fine composition grid over the full range the simulation will sample, including metastable compositions. Plot them to find extrapolation pathologies.
- Record database name, version, and literature source; license terms apply to many databases.

### Workflow 2: Validate the free energies and their derivatives

**Inputs:** per-phase G(c) and dG/dc at the simulation temperature.
**Checks:** derivative consistency, convexity where it is assumed, and the common tangent against the equilibrium calculation.

```python
# Execution-verified (numpy 2.5.2, scipy 1.18.0): regular-solution test system at
# T = 1000 K; analytic dG/dc matches finite differences; common tangent ca = 0.1597,
# cb = 0.9217 with equal diffusion potential to 2e-12 J/mol.
import numpy as np
from scipy.optimize import fsolve

R_GAS = 8.314462618  # J/(mol K)


def regular_solution(GA, GB, omega, T):
    def G(c):
        return (1 - c) * GA + c * GB + R_GAS * T * (c * np.log(c) + (1 - c) * np.log(1 - c)) + omega * c * (1 - c)

    def dG(c):
        return GB - GA + R_GAS * T * np.log(c / (1 - c)) + omega * (1 - 2 * c)
    return G, dG


def common_tangent(Ga, dGa, Gb, dGb, guess_a, guess_b):
    """Equal diffusion potential and equal grand potential (G - mu c)."""
    def eqs(vv):
        ca, cb = vv
        mu = dGa(ca)
        return [dGb(cb) - mu, (Gb(cb) - mu * cb) - (Ga(ca) - mu * ca)]
    ca, cb = fsolve(eqs, [guess_a, guess_b], xtol=1e-12)
    return float(ca), float(cb)
```

- Compare the common-tangent compositions with pycalphad `equilibrium` at the same T. They must agree to within solver tolerance, or the free-energy transfer is wrong (units, reference states, sublattice conversion).
- For regular solutions with Ω > 2RT, a miscibility gap and spinodal exist. KKS partitioning can then become non-unique (Workflow 3).

### Workflow 3: KKS partitioning and driving force

```python
# Execution-verified (numpy 2.5.2, scipy 1.18.0): for c on the equilibrium tie-line, KKS
# returns the common-tangent compositions at h = 0.1, 0.5, 0.9 with driving force <= 2e-11
# J/mol; off equilibrium (c = 0.5, h = 0.3) the driving force is -1259 J/mol.
import numpy as np
from scipy.optimize import brentq


def kks_partition(c, h, dGa, dGb, eps=1e-9):
    """Solve c = (1-h) ca + h cb with dGa(ca) = dGb(cb). Raises if the root is missing or
    non-unique, both of which signal a thermodynamic or numerical problem."""
    if h < eps:
        return c, np.nan
    if h > 1 - eps:
        return np.nan, c

    def cb_of(ca):
        return (c - (1 - h) * ca) / h

    def g(ca):
        return dGa(ca) - dGb(cb_of(ca))
    lo = max(eps, (c - h * (1 - eps)) / (1 - h))
    hi = min(1 - eps, (c - h * eps) / (1 - h))
    xs = np.linspace(lo + 1e-12, hi - 1e-12, 400)
    vals = np.array([g(x) for x in xs])
    roots = np.nonzero(np.diff(np.sign(vals)))[0]
    if len(roots) == 0:
        raise ValueError("no admissible KKS root in the composition bounds")
    if len(roots) > 1:
        raise ValueError(f"{len(roots)} KKS roots: non-unique partitioning (check miscibility/spinodal)")
    ca = brentq(g, xs[roots[0]], xs[roots[0] + 1], xtol=1e-14)
    return float(ca), float(cb_of(ca))


def kks_driving_force(ca, cb, Ga, Gb, dGa):
    """f_b(cb) - f_a(ca) - mu (cb - ca); negative favours beta growth."""
    return Gb(cb) - Ga(ca) - dGa(ca) * (cb - ca)
```

**Flat-interface test:** set c(x) = (1 − h) c_α^eq + h c_β^eq across a diffuse interface. A correct implementation returns the equilibrium compositions everywhere and zero driving force, so the interface must not move.

**MOOSE:** the KKS kernels enforce the same conditions as coupled nonlinear equations:

- `KKSPhaseConcentration` enforces the mixture rule; `KKSPhaseChemicalPotential` enforces equal potentials.
- `KKSSplitCHCRes`, with `SplitCHWRes` and `CoupledTimeDerivative`, gives split Cahn–Hilliard; `KKSACBulkF` and `KKSACBulkC` give the Allen–Cahn bulk terms.
- Use the `KKSMulti*` versions for multiphase, nested-solve versions (e.g. `NestedKKSACBulkF`) to solve partitioning locally, and `SLKKS*` for sublattice models.
- The example inputs are in `modules/phase_field/examples/kim-kim-suzuki/`.

### Workflow 4: Choose KKS or grand potential and interpolation

| Situation | Recommended formulation | Reason |
|---|---|---|
| Binary/ternary with CALPHAD (non-parabolic) free energies | KKS (nested or coupled) | Handles general convex free energies; partitioning solved explicitly |
| Free energies parabolic/dilute, many phases/grains | Grand potential | μ as primary variable; efficient; MOOSE documents it for parabolic/ideal/dilute cases |
| Sublattice phases (ordered intermetallics, σ phase) | Sublattice KKS (SLKKS) | Partitioning per sublattice |
| Strong non-convexity (miscibility gap within a phase) | Re-examine model; avoid unconstrained KKS | Non-unique partitioning |

**Parabolic approximation of CALPHAD energies:**

- Fit each phase's G(c) with a parabola around its expected composition, with the curvature from CALPHAD at that composition.
- Check that the parabolas reproduce the common tangent and the driving forces over the composition range actually sampled.
- Report the maximum free-energy error over that range.

### Workflow 5: Kinetics, interface calibration, and validation

1. **Mobility:** convert database atomic mobilities, or measured interdiffusion coefficients, to the phase-field chemical mobility per phase. Interpolate with h(η) or the formulation's recommended rule, and keep track of units (m²/s and J/m³).
2. **Interface:** choose the width ℓ (resolved by at least ~5–10 grid points, per the solver's convergence study). Set the gradient and barrier coefficients from the target interface energy σ. If σ is uncertain, calibrate it with [inverse-phase-field-modeling](../inverse-phase-field-modeling/SKILL.md) rather than guessing.
3. **Homogeneous checks:** equilibrium phase fractions in a closed system must match the CALPHAD lever rule. Solute partitioning across a flat interface must match tie-line compositions.
4. **Kinetic checks:**
   - interface velocity for a planar front against sharp-interface analytical solutions where available;
   - LSW-type coarsening trends for precipitates where its assumptions hold.
5. **Experimental comparison:** phase fractions against time, precipitate size distributions, and segregation profiles (atom probe, EDS), at the modelled temperature and composition.
6. **Interface-width sensitivity:** repeat key results at two widths. KKS should make them nearly width-independent; residual dependence indicates trapping or anti-trapping effects that need special treatment, especially in solidification.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Interface excess chemical energy | Kinetics depend strongly on interface width | Non-KKS interpolation of one composition | Width sensitivity study | KKS or grand-potential formulation |
| Wrong equilibrium | Phase fractions or partitioning disagree with CALPHAD | Unit, reference-state, or V_m errors; sublattice conversion | Homogeneous and flat-interface tests vs pycalphad | Fix transfer; consistent units and V_m |
| Non-unique partitioning | Solver oscillates, KKS root jumps | Non-convex free energy, miscibility gap | Count roots across interface states | Restrict composition range; reformulate; avoid spinodal region |
| Extrapolated Gibbs energies | Spurious driving forces in supersaturated or interface regions | Database used outside assessment range | Plot G and dG/dc over full sampled range | Constrain range; parabolic fits validated locally |
| Missing or invented mobilities | Kinetics off by orders of magnitude | No mobility database; guessed coefficients | Compare with measured diffusivity | Use assessed mobilities or calibrated values with UQ |
| Grand-potential misuse | Errors with non-invertible c(μ) | Formulation assumes convex, invertible free energy | Check convexity and invertibility | Use KKS or parabolic approximations |
| Mass loss | Total solute drifts | Chemical-potential-only grand-potential form | Track integral of c | Add concentration variable / conservative form |
| Under-resolved interface | Grid-dependent results | Width spans too few cells | Mesh refinement study | Refine mesh; adaptive meshing |
| Solute trapping artifacts | Unphysical partitioning in fast solidification | Diffuse-interface kinetic artifacts | Velocity-dependent partition analysis | Anti-trapping current or thin-interface corrections |

## Best Practices

- Validate the free-energy transfer first: homogeneous equilibrium, common tangent, and flat-interface zero driving force.
- Use KKS or grand-potential formulations for quantitative alloy kinetics; avoid single-composition interpolation.
- Plot Gibbs energies and derivatives over every composition the simulation can reach, not just near equilibrium.
- Keep units explicit (J/mol → J/m³ via V_m; mobilities in m⁵/(J·s) or the model's form).
- Separate thermodynamic (CALPHAD) from kinetic (mobility, interface) calibration, and give each its own uncertainty.
- Run interface-width sensitivity and mesh convergence on the reported observables.
- Record database provenance, assessment ranges, licenses, and code versions.

## Integration with Other Skills

- **[calphad-workflow](../../thermodynamics-calphad/calphad-workflow/SKILL.md):** Supplies assessed Gibbs energies, equilibrium calculations, and database practice that this coupling consumes.
- **[phase-field-workflow](../phase-field-workflow/SKILL.md):** General phase-field formulations, numerics, and convergence practice for the coupled model.
- **[inverse-phase-field-modeling](../inverse-phase-field-modeling/SKILL.md):** Calibrates interface energy and kinetic parameters once thermodynamics are fixed by CALPHAD.
- **[fem-multiphysics](../../continuum-modeling/fem-multiphysics/SKILL.md):** MOOSE/FEM practice for solving coupled KKS or grand-potential equations, including elasticity.
- **[ebsd-microstructure-reconstruction](../ebsd-microstructure-reconstruction/SKILL.md):** Experimental microstructures for initial conditions and validation of coupled simulations.
- **[neural-microstructure-validation](../neural-microstructure-validation/SKILL.md):** Metrics for comparing coupled-model predictions or surrogates with references.
- **[reproducibility-workflow](../../scientific-data/reproducibility-workflow/SKILL.md):** Versioning of databases, generated free-energy expressions, and input files.

## Key References

1. Kim, S. G., Kim, W. T., & Suzuki, T. (1999). *Phase-field model for binary alloys.* Physical Review E, 60, 7186-7197. https://doi.org/10.1103/PhysRevE.60.7186
2. Plapp, M. (2011). *Unified derivation of phase-field models for alloy solidification from a grand-potential functional.* Physical Review E, 84, 031601. https://doi.org/10.1103/PhysRevE.84.031601
3. Choudhury, A., & Nestler, B. (2012). *Grand-potential formulation for multicomponent phase transformations combined with thin-interface asymptotics of the double-obstacle potential.* Physical Review E, 85, 021602. https://doi.org/10.1103/PhysRevE.85.021602
4. Eiken, J., Böttger, B., & Steinbach, I. (2006). *Multiphase-field approach for multicomponent alloys with extrapolation scheme for numerical application.* Physical Review E, 73, 066122. https://doi.org/10.1103/PhysRevE.73.066122
5. Otis, R., & Liu, Z.-K. (2017). *pycalphad: CALPHAD-based Computational Thermodynamics in Python.* Journal of Open Research Software, 5, 1. https://doi.org/10.5334/jors.140
6. Lukas, H., Fries, S. G., & Sundman, B. (2007). *Computational Thermodynamics: The Calphad Method.* Cambridge University Press. https://doi.org/10.1017/CBO9780511804137
7. Attari, V., Honarmandi, P., Duong, T., Sauceda, D. J., Allaire, D., & Arróyave, R. (2020). *Uncertainty propagation in a multiscale CALPHAD-reinforced elastochemical phase-field model.* Acta Materialia, 183, 452-470. https://doi.org/10.1016/j.actamat.2019.11.031
8. Idaho National Laboratory. *MOOSE phase_field module documentation (KKS, grand potential, CALPHAD).* https://mooseframework.inl.gov/modules/phase_field/index.html
