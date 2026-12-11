---
name: rve-homogenization-workflow
domain: continuum-modeling
maturity: draft
tools:
  - DAMASK
  - numpy
  - scipy
  - FEniCSx
  - MOOSE
tested_versions:
  # Documented, not execution-verified here: DAMASK 3.1.0 (PyPI damask; grid solver load
  # cases, homogenization schemes, damask.Result).
  DAMASK: "unknown"
  # Execution-verified: orientation-averaged Voigt/Reuss/Hill estimates, FFT (Moulinec-Suquet)
  # homogenization of conductivity, Hashin-Shtrikman bounds and RVE ensembles
  # (Workflows 1-4) ran with these versions (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
requires_gpu: false
estimated_runtime: hours-to-days
---

# RVE and Computational Homogenization

## Description

This skill covers predicting effective properties of heterogeneous microstructures with representative and statistical volume elements (RVE/SVE). It includes:

- scale separation and representativeness;
- Voigt, Reuss, Hill, and Hashin–Shtrikman bounds;
- the Hill–Mandel condition and periodic, kinematic, and static boundary conditions;
- effective anisotropic stiffness and transport properties;
- FFT-based and FEM-based solvers, and nonlinear and crystal-plasticity homogenization with DAMASK;
- voxel and mesh resolution, RVE-size convergence over ensembles;
- localization and uncertainty in effective properties.

Invoke it when microstructure-sensitive properties must be predicted from EBSD, phase-field, or synthetic microstructures.

## Domain Context

**Scale separation.** Homogenization replaces a heterogeneous microstructure with an equivalent homogeneous material. This requires scale separation: the microstructural length (grain, inclusion, pore size) must be much smaller than the length over which macroscopic fields vary. Near free surfaces, notches, or steep gradients the assumption fails and effective properties lose meaning.

**Volume elements:**

- An **RVE** is large enough that its apparent property is independent of size and boundary conditions.
- A smaller **SVE** gives apparent properties that vary between realizations and depend on boundary conditions. Kinematic (displacement) boundary conditions bound the effective stiffness from above, static (traction) ones from below, and periodic conditions typically converge fastest (Ostoja-Starzewski 2006).
- Kanit et al. (2003) defined RVE size statistically: the number of realizations of a given volume needed to estimate the effective property within a tolerance. A small volume can be "representative" only with many realizations, and its mean can still be biased.

**Microstructure-free bounds and estimates:**

- **Voigt** (uniform strain) and **Reuss** (uniform stress) bound the effective stiffness. Their average is the **Hill** estimate (Hill 1952).
- **Hashin–Shtrikman** bounds are tighter for statistically isotropic mixtures.
- For polycrystals, orientation averaging of the single-crystal stiffness gives Voigt/Reuss/Hill moduli. These depend on texture, not on grain morphology.

**Full-field methods** resolve the actual microstructure:

- **FFT-based solvers** (Moulinec & Suquet 1998; review in Schneider 2021) work directly on voxel images with periodic boundary conditions.
- **FEM** handles complex geometry and non-periodic boundary conditions.

**The Hill–Mandel condition**, ⟨σ:ε⟩ = ⟨σ⟩:⟨ε⟩, ensures energetic consistency between scales and is satisfied by periodic, uniform-kinematic, and uniform-traction boundary conditions (Hill 1963).

**Nonlinear homogenization** for plasticity and damage depends on the load path and loses scale separation when strain localizes. Localization bands spanning the volume make the "effective" response volume-dependent. [EXPERT REVIEW NEEDED: criteria for when localization invalidates first-order homogenization for a given material class]

## When to Use This Skill

- Use when predicting effective elastic, thermal, or transport properties from a voxel or mesh microstructure (EBSD-based, phase-field output, CT, or synthetic).
- Use when computing anisotropic effective stiffness of textured polycrystals.
- Use when coupling crystal-plasticity grains to macroscopic stress–strain response through an RVE.
- Use when quantifying how microstructure statistics (grain size, phase fraction, morphology, texture) change effective properties, with uncertainty.
- Use when checking whether a simulated volume is large enough to be representative.

## When Not to Use This Skill

- **Without scale separation:** thin films, components a few grains thick, near-surface or notch regions.
- **When localization spans the volume:** fracture, shear banding. Effective properties are then volume-dependent; use regularized or multiscale fracture approaches.
- **When a single small microstructure would be presented as "the" property.** That is an SVE result with realization uncertainty.
- **For properties controlled by rare features** (largest pore, weakest link) where averages are irrelevant.

## Core Concepts

- **RVE vs SVE:** Size-independent versus realization-dependent apparent properties. Report which one you have.
- **Boundary conditions:**
  - kinematic (uniform displacement gradient on the boundary);
  - static (uniform traction);
  - periodic (periodic fluctuation with an imposed mean strain);
  - mixed (some stress and some strain components prescribed, as in DAMASK load cases where `x` marks the complementary components).
- **Voigt/Reuss/Hill:** The arithmetic mean of stiffness, the inverse of the mean compliance, and their average. Exact bounds only for the respective uniform-field assumptions.
- **Hashin–Shtrikman bounds:** The best bounds for isotropic two-phase mixtures given only volume fractions and phase properties.
- **Hill–Mandel:** Equality of volume-averaged microscopic power and macroscopic power. It must hold for the chosen boundary conditions, and it is a useful solver check.
- **Resolution:** Voxels per grain or inclusion diameter, or elements per feature. Interface-dominated fields (stress concentrations) converge more slowly than averages.
- **Ensemble statistics:** Mean and spread over independent microstructure realizations. The spread shrinks with volume size; bias may persist for small volumes.
- **Localization:** Concentration of strain in bands or hot spots. Field statistics (e.g. 99th-percentile stress) converge much more slowly than averages.

## Key Workflows

### Workflow 1: Orientation-averaged bounds for polycrystals

**Inputs:** single-crystal stiffness, orientation list with volume fractions (from EBSD or texture models).
**Outputs:** Voigt, Reuss, and Hill effective stiffness tensors (anisotropic when textured).

```python
# Execution-verified (numpy 2.5.2): Cu (C11 = 168.4, C12 = 121.4, C44 = 75.4 GPa), 2000
# random orientations -> G_V = 54.64, G_R = 40.04, G_H = 47.34 GPa (analytic random texture:
# 54.64 / 40.03 / 47.34); the bulk modulus 137.07 GPa is rotation invariant.
import numpy as np

VOIGT_PAIRS = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def voigt_to_tensor(C6):
    C = np.zeros((3, 3, 3, 3))
    for I, (i, j) in enumerate(VOIGT_PAIRS):
        for J, (k, l) in enumerate(VOIGT_PAIRS):
            for a, b in ((i, j), (j, i)):
                for c, d in ((k, l), (l, k)):
                    C[a, b, c, d] = C6[I, J]
    return C


def tensor_to_voigt(C):
    return np.array([[C[i, j, k, l] for (k, l) in VOIGT_PAIRS] for (i, j) in VOIGT_PAIRS])


def cubic_stiffness(c11, c12, c44):
    C6 = np.zeros((6, 6))
    C6[:3, :3] = c12
    np.fill_diagonal(C6[:3, :3], c11)
    C6[3:, 3:] = np.eye(3) * c44
    return C6


def rotate_stiffness(C6_crystal, R):
    """R maps crystal-frame vectors to sample-frame vectors (check your orientation convention)."""
    C = voigt_to_tensor(C6_crystal)
    return tensor_to_voigt(np.einsum("ai,bj,ck,dl,ijkl->abcd", R, R, R, R, C, optimize=True))


def voigt_reuss_hill(C6_list, weights=None):
    """Compliance averaging uses Mandel notation so the 6x6 inverse is consistent."""
    w = np.ones(len(C6_list)) / len(C6_list) if weights is None else np.asarray(weights) / np.sum(weights)
    CV = sum(wi * Ci for wi, Ci in zip(w, C6_list))
    M = np.diag([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    SM = sum(wi * np.linalg.inv(M @ Ci @ M) for wi, Ci in zip(w, C6_list))
    CR = np.linalg.inv(M) @ np.linalg.inv(SM) @ np.linalg.inv(M)
    return CV, CR, 0.5 * (CV + CR)


def isotropic_moduli(C6):
    K = (C6[0, 0] + C6[1, 1] + C6[2, 2] + 2 * (C6[0, 1] + C6[1, 2] + C6[0, 2])) / 9
    G = (C6[0, 0] + C6[1, 1] + C6[2, 2] - (C6[0, 1] + C6[1, 2] + C6[0, 2])
         + 3 * (C6[3, 3] + C6[4, 4] + C6[5, 5])) / 15
    return float(K), float(G)
```

- With finite orientation samples, the averaged tensor is slightly anisotropic even for "random" texture. In the test, the |C11 − C22| imbalance fell from 8 GPa at 20 orientations to 0.4 GPa at 2000. Use enough orientations, or EBSD-measured textures.
- Orientation-convention errors (see EBSD and crystal-plasticity skills) silently rotate the anisotropy. Round-trip check the rotation direction.

### Workflow 2: Full-field FFT homogenization (periodic voxel microstructures)

```python
# Execution-verified (numpy 2.5.2): laminate stripes reproduce exact k_xx = harmonic mean
# 1.8182 and k_yy = arithmetic mean 5.5000; random disks (f = 0.324, contrast 10) give
# k_eff = 1.836 inside the 2D Hashin-Shtrikman bounds [1.721, 2.877]; Hill-Mandel
# <q.e> = 1.83557 vs <q>.<e> = 1.83579.
import numpy as np


def fft_conductivity(k, E=(1.0, 0.0), tol=1e-8, max_iter=5000):
    """Moulinec-Suquet basic scheme for div(k grad T) = 0, periodic fluctuations, mean
    gradient E. Returns (mean flux, iterations, local gradient field)."""
    ny, nx = k.shape
    k0 = 0.5 * (k.min() + k.max())                        # reference medium
    xi_y = 2 * np.pi * np.fft.fftfreq(ny)[:, None]
    xi_x = 2 * np.pi * np.fft.fftfreq(nx)[None, :]
    xi2 = xi_x**2 + xi_y**2
    xi2[0, 0] = 1.0
    e = np.stack([np.full((ny, nx), E[0]), np.full((ny, nx), E[1])])
    for it in range(max_iter):
        tau = (k - k0) * e
        tx, ty = np.fft.fft2(tau[0]), np.fft.fft2(tau[1])
        proj = (xi_x * tx + xi_y * ty) / (k0 * xi2)
        ex_hat, ey_hat = -xi_x * proj, -xi_y * proj
        ex_hat[0, 0], ey_hat[0, 0] = E[0] * nx * ny, E[1] * nx * ny
        e_new = np.stack([np.real(np.fft.ifft2(ex_hat)), np.real(np.fft.ifft2(ey_hat))])
        err = np.linalg.norm(e_new - e) / np.linalg.norm(e)
        e = e_new
        if err < tol:
            break
    return (k * e).reshape(2, -1).mean(axis=1), it + 1, e


def hashin_shtrikman_2d(k1, k2, f2):
    f1 = 1 - f2
    return (k1 + f2 / (1 / (k2 - k1) + f1 / (2 * k1)),
            k2 + f1 / (1 / (k1 - k2) + f2 / (2 * k2)))
```

The same scheme extends to linear elasticity, with the elastic Green operator, and to nonlinear constitutive laws, with Newton or conjugate-gradient variants (Schneider 2021). The basic scheme's iteration count grows with phase contrast. Infinite contrast (pores, rigid inclusions) needs accelerated or polarization schemes.

**Verification before production:**

- laminate exact solutions;
- Hashin–Shtrikman bounds for random mixtures;
- the Hill–Mandel identity;
- resolution convergence (voxels per inclusion).

### Workflow 3: RVE-size convergence with ensembles

```python
# Execution-verified (numpy 2.5.2): 8 random-disk realizations per size (fixed disk radius 7
# voxels, same area fraction target): size 32 -> mean 2.363, CV 0.275; size 64 -> 1.951, 0.062;
# size 128 -> 1.877, 0.058. Small volumes are biased, not just noisy.
import numpy as np


def random_disks(n, n_disks, radius, rng):
    y, x = np.mgrid[0:n, 0:n] + 0.5
    m = np.zeros((n, n), bool)
    for cy, cx in rng.uniform(0, n, size=(n_disks, 2)):
        dy = np.minimum(np.abs(y - cy), n - np.abs(y - cy))
        dx = np.minimum(np.abs(x - cx), n - np.abs(x - cx))
        m |= dx**2 + dy**2 < radius**2
    return m


def ensemble_by_size(sizes, n_real, make_micro, solve, seed0=100):
    """make_micro(size, rng) -> microstructure; solve(micro) -> scalar property.
    Example: make_micro = lambda s, rng: random_disks(s, int(40 * (s / 128) ** 2) + 1, 7, rng)
             solve = lambda m: fft_conductivity(np.where(m, 10.0, 1.0))[0][0]"""
    out = {}
    for size in sizes:
        vals = np.array([solve(make_micro(size, np.random.default_rng(seed0 + i))) for i in range(n_real)])
        out[size] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)),
                     "sem": float(vals.std(ddof=1) / np.sqrt(n_real))}
    return out
```

**Acceptance criterion:** both of the following must hold.

1. The ensemble mean changes by less than the tolerance between the two largest sizes.
2. The standard error at the chosen size is below the tolerance.

Report size, number of realizations, mean, standard deviation, and boundary conditions. For anisotropic or textured microstructures, check convergence for each tensor component of interest.

### Workflow 4: Boundary-condition sensitivity

For the same microstructure, solve with kinematic, static, and periodic boundary conditions (FEM), or with periodic and mixed load cases (FFT). Then:

- **Expect the ordering:** static ≤ periodic ≤ kinematic for stiffness of SVEs. A violated ordering signals a solver or post-processing error.
- **Measure the gap:** the gap between kinematic and static estimates measures non-representativeness. It shrinks as the volume grows.
- **Choose deliberately:** periodic boundary conditions on a non-periodic (e.g. EBSD-cropped) microstructure introduce artificial boundary grains. Mirror the microstructure, add a buffer layer, or compare with non-periodic boundary conditions.

### Workflow 5: Polycrystal homogenization with crystal plasticity (DAMASK)

```python
# NOT EXECUTED HERE. DAMASK 3.1.0 names: damask.GeomGrid (not damask.Grid),
# damask.ConfigMaterial, damask.LoadcaseGrid, damask.Result.
import numpy as np
import damask

grid = damask.GeomGrid.load_DREAM3D("ebsd_rve.dream3d")          # or GeomGrid.from_Voronoi_tessellation
# Load case for the grid solver (YAML): mixed boundary conditions, 'x' marks complementary components.
#   loadstep:
#     - boundary_conditions:
#         mechanical:
#           F_dot: [[1.0e-3, 0, 0], [0, x, 0], [0, 0, x]]
#           P:     [[x, x, x], [x, 0, x], [x, x, 0]]
#       discretization: {t: 50, N: 200}
#       f_out: 4
r = damask.Result("rve_tensionX.hdf5")
r.add_stress_Cauchy()
r.add_strain()
# Volume-averaged macroscopic response (DAMASK how-to practice: average the per-point values)
sigma = r.view(output="sigma").place("sigma")
avg = {inc: np.average(s[:, 0, 0]) for inc, s in sigma.items()}
```

- Homogenization schemes inside a material point: `pass` (one constituent), `isostrain` (Taylor), and `RGC` (relaxed grain cluster). They are distinct from full-field grid solving.
- `P` is the first Piola–Kirchhoff stress. Convert to Cauchy stress (`add_stress_Cauchy`) before comparing with engineering or true stress data.
- Converge grid resolution (voxels per grain) and grain count. Use several realizations for texture-dependent properties.

### Workflow 6: Microstructure-sensitive property prediction with uncertainty

1. Generate or reconstruct an ensemble of microstructures matching measured statistics (EBSD, phase-field outputs).
2. Compute effective properties for each, at converged size and resolution.
3. Report the distribution (mean, spread) and its sensitivity to the statistical descriptors (phase fraction, grain size, texture strength).
4. Fit a surrogate over descriptors if design exploration is needed, and validate it on held-out microstructures.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Single small volume reported as property | Different answers for each new sample | SVE treated as RVE | Ensemble statistics vs size | Converge size; report realization spread |
| Small-volume bias | Mean shifts systematically with size | Too few features; boundary effects | Mean vs size trend | Larger volumes; periodic BCs |
| BC artifacts | Stiff/soft boundary layers | Kinematic/static BCs on small volumes | Compare BC types | Periodic BCs or larger volume; report BC gap |
| Under-resolved voxels | Property drifts with resolution | Too few voxels per feature | Resolution study | Refine; sub-voxel interface treatment |
| Hill–Mandel violated | Energy mismatch between scales | Inconsistent BCs or averaging | Compare ⟨σ:ε⟩ with ⟨σ⟩:⟨ε⟩ | Consistent BCs and volume averaging |
| Wrong orientation convention | Anisotropy rotated | Passive/active rotation mix-up | Single-crystal round trip | Fix convention; test oriented single crystal |
| Stress measure confusion | Mismatch to experiments | First Piola–Kirchhoff compared with Cauchy/engineering stress | Check stress definitions | Convert explicitly |
| Localization mis-homogenized | Volume-dependent softening | Shear bands across volume | Field maps; size dependence | Regularized models; report as non-homogenizable |
| Slow FFT convergence | Thousands of iterations; stalls | High phase contrast in basic scheme | Iteration count vs contrast | Accelerated/polarization schemes |
| Non-periodic microstructure with periodic BCs | Artificial grains at edges | Cropped EBSD map treated as periodic | Inspect boundary grains | Mirror, buffer, or non-periodic BCs |

## Best Practices

- Verify solvers on laminates, bounds, and Hill–Mandel before using them on real microstructures.
- Converge resolution and volume size with ensembles. Report mean, spread, and the number of realizations.
- State the boundary conditions, and compare at least two types for SVE-scale volumes.
- Use texture- and orientation-convention-checked inputs from EBSD or crystal-plasticity workflows.
- Separate average properties (fast convergence) from local field statistics (slow convergence) in claims.
- Convert stress measures explicitly before comparing with experiments.
- Treat localized failure as outside first-order homogenization.

## Integration with Other Skills

- **[crystal-plasticity-workflow](../crystal-plasticity-workflow/SKILL.md):** Constitutive models for grains inside polycrystal RVEs; shares orientation and convergence practice.
- **[fem-multiphysics](../fem-multiphysics/SKILL.md):** FEM-based RVE solves with kinematic, static, or periodic boundary conditions.
- **[ebsd-microstructure-reconstruction](../../phase-field-microstructure/ebsd-microstructure-reconstruction/SKILL.md):** Measured grain maps and textures as RVE inputs.
- **[phase-field-workflow](../../phase-field-microstructure/phase-field-workflow/SKILL.md):** Simulated microstructures whose effective properties are homogenized.
- **[fatigue-analysis-workflow](../fatigue-analysis-workflow/SKILL.md):** Local field statistics from RVEs inform fatigue-indicator parameters.
- **[gaussian-process-materials](../../surrogate-active-learning/gaussian-process-materials/SKILL.md):** Surrogates mapping microstructure descriptors to effective properties.
- **[surrogate-validation](../../surrogate-active-learning/surrogate-validation/SKILL.md):** Validation of microstructure–property surrogates on held-out realizations.

## Key References

1. Hill, R. (1963). *Elastic properties of reinforced solids: Some theoretical principles.* Journal of the Mechanics and Physics of Solids, 11, 357-372. https://doi.org/10.1016/0022-5096(63)90036-X
2. Hill, R. (1952). *The Elastic Behaviour of a Crystalline Aggregate.* Proceedings of the Physical Society A, 65, 349-354. https://doi.org/10.1088/0370-1298/65/5/307
3. Kanit, T., Forest, S., Galliet, I., Mounoury, V., & Jeulin, D. (2003). *Determination of the size of the representative volume element for random composites: statistical and numerical approach.* International Journal of Solids and Structures, 40, 3647-3679. https://doi.org/10.1016/S0020-7683(03)00143-4
4. Moulinec, H., & Suquet, P. (1998). *A numerical method for computing the overall response of nonlinear composites with complex microstructure.* Computer Methods in Applied Mechanics and Engineering, 157, 69-94. https://doi.org/10.1016/S0045-7825(97)00218-1
5. Schneider, M. (2021). *A review of nonlinear FFT-based computational homogenization methods.* Acta Mechanica, 232, 2051-2100. https://doi.org/10.1007/s00707-021-02962-1
6. Geers, M. G. D., Kouznetsova, V. G., & Brekelmans, W. A. M. (2010). *Multi-scale computational homogenization: Trends and challenges.* Journal of Computational and Applied Mathematics, 234, 2175-2182. https://doi.org/10.1016/j.cam.2009.08.077
7. Ostoja-Starzewski, M. (2006). *Material spatial randomness: From statistical to representative volume element.* Probabilistic Engineering Mechanics, 21, 112-132. https://doi.org/10.1016/j.probengmech.2005.07.007
8. Roters, F., et al. (2019). *DAMASK – The Düsseldorf Advanced Material Simulation Kit for modeling multi-physics crystal plasticity, thermal, and damage phenomena from the single crystal up to the component scale.* Computational Materials Science, 158, 420-478. https://doi.org/10.1016/j.commatsci.2018.04.030
