---
name: ebsd-microstructure-reconstruction
domain: phase-field-microstructure
maturity: draft
tools:
  - MTEX
  - orix
  - DREAM3D-NX
  - DAMASK
  - numpy
  - scipy
tested_versions:
  # Documented, not execution-verified here: MTEX 7.2.0 (MATLAB), orix 0.15.0 (Python >=3.10),
  # DREAM3D-NX (simplnx filters), DAMASK 3.1.0 (Python package damask).
  MTEX: "unknown"
  orix: "unknown"
  DAMASK: "unknown"
  # Execution-verified: Bunge rotation matrices, cubic disorientation, union-find grain
  # segmentation, grain statistics and order-parameter colouring (Workflows 2-5) ran with
  # these versions (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
requires_gpu: false
estimated_runtime: minutes-to-hours
---

# EBSD Microstructure Reconstruction

## Description

This skill connects electron backscatter diffraction (EBSD) data to computational microstructure models. It covers:

- data formats, orientation representations, and reference-frame conventions;
- crystal symmetry, phase identification, and orientation maps;
- non-indexed points, noise reduction, and reconstruction bias;
- grain segmentation with misorientation thresholds;
- grain-size distributions, grain-boundary networks, triple junctions, texture, and orientation distribution functions;
- stereological limits of 2D sections;
- export to phase-field and crystal-plasticity simulations, and synthetic versus measured microstructures.

Invoke it when an experimental EBSD map becomes the initial condition, validation target, or statistical basis of a simulation.

## Domain Context

**What an EBSD map is.** It is a grid (square or hexagonal) of measured crystal orientations, phase labels, and quality indicators (confidence index, image quality, band contrast, fit) on a *2D section* of the sample.

**Grains are a reconstruction choice.** Grains are not measured directly. A segmentation algorithm groups neighbouring points whose disorientation is below a threshold, after decisions about:

- non-indexed points;
- noise filtering;
- minimum grain size;
- twin boundaries;
- the treatment of low-angle boundaries.

These choices change grain counts, size distributions, and boundary networks, so they are part of the scientific result. Thresholds are conventions:

- MTEX's grain-reconstruction guide uses 15° as its default in one page and 10° in the `calcGrains` example;
- DREAM3D-NX's segmentation documentation calls 5° an industry-standard default.

Report the threshold, and test sensitivity to it.

**Reference frames.** These cause the most consequential silent errors. Orientation data relate crystal axes to a sample frame, and vendors and software differ in:

- the sample-frame axes relative to the map (x right / y down, rotations between "spatial" and "Euler" frames);
- the Euler convention (Bunge ZXZ is standard) and its direction (crystal-to-sample versus sample-to-crystal);
- units (radians in `.ang`; degrees in `.ctf`);
- hexagonal-axis conventions (e.g. an EDAX +30° φ₂ shift).

Rowenhorst et al. (2015) give consistent conversion rules. Where each tool handles these:

- **orix:** `Orientation.from_euler` assumes Bunge, radians, `direction="lab2crystal"`.
- **MTEX 7.x:** frame corrections are set at import (`EBSD.load(..., 'setting', N)` for EDAX settings, or `'EulerCorrection', ...`) and stored in `ebsd.EulerCorrection`. Older `setMTEXpref` axis-direction options belong to 6.x-era usage.
- **DREAM3D-NX:** dedicated `RotateEulerRefFrameFilter` and `RotateSampleRefFrameFilter`.

**2D sections are not 3D microstructures.** Section sizes are smaller than 3D grain sizes, and boundary-network topology differs: 2D triple points are not 3D triple lines. Stereological corrections apply only under shape assumptions. A 2D EBSD map used as a 3D simulation input requires either 3D characterization (serial sectioning, 3D EBSD) or statistically matched synthetic generation. [EXPERT REVIEW NEEDED: choice of stereological correction for non-equiaxed or textured grain structures]

**Cleanup is not verification.** Filling non-indexed points, smoothing orientations, and removing small grains make maps look clean. They can also invent grains or boundaries that were never measured, or erase real features such as fine twins and subgrains. Cleaned maps must be compared with the raw data, and the fraction of modified points reported.

## When to Use This Skill

- Use when converting measured EBSD maps into grain-labelled, orientation-assigned microstructures for phase-field, crystal-plasticity, or homogenization simulations.
- Use when extracting grain-size distributions, misorientation distributions, texture, or boundary statistics for model validation.
- Use when generating synthetic microstructures statistically matched to EBSD data.
- Use when auditing a reconstruction for threshold, cleanup, or reference-frame errors.
- Use when comparing simulated and measured textures or grain statistics.

## When Not to Use This Skill

- **For phase identification when phases have nearly identical patterns.** EBSD alone may not separate them; combine with EDS or diffraction.
- **For heavily deformed or nanocrystalline material with low indexing rates.** Reconstructed grains are then unreliable; consider TKD, high-resolution EBSD, or other methods.
- **To infer true 3D grain shapes and connectivity from a single section without assumptions.**
- **When the microstructure feature of interest is below the step size.** Undersampled maps cannot resolve it, whatever the processing.

## Core Concepts

- **Orientation representation:** Bunge Euler angles (φ₁, Φ, φ₂), rotation matrices, quaternions, axis–angle, Rodrigues vectors. Store a documented convention and convert explicitly.
- **Crystal symmetry and disorientation:** The misorientation between two orientations is ambiguous up to crystal symmetry. The *disorientation* is the minimum angle over symmetry operators. For cubic crystals the maximum possible disorientation is about 62.8°.
- **Indexing quality:** Confidence index, image quality, MAD/fit, and band contrast. Low values flag unreliable points. Treat them as missing, not as true orientations.
- **Segmentation threshold:** The maximum disorientation between neighbours within one grain. Typical choices are 2–5° for low-angle boundaries and 10–15° for high-angle grains.
- **Minimum grain size:** Removes noise "grains" of a few pixels. In MTEX, `minPixel` marks such points as not indexed rather than merging them.
- **Gap closing:** MTEX's `alpha` parameter closes non-indexed areas narrower than about 2α pixel spacings, letting neighbouring grains absorb them. It is a spatial-closing radius, not a clustering method.
- **Special boundaries:** Coincidence-site-lattice boundaries such as Σ3 twins (60° about ⟨111⟩ in FCC). Whether twins count as separate grains is an analysis decision.
- **Texture and ODF:** The orientation distribution of grains or pixels. Use area weighting consistently, and report texture index or pole figures with the kernel used.
- **Stereology:** Relating 2D section statistics to 3D quantities under shape assumptions.

## Key Workflows

### Workflow 1: Load data with verified units and frames

```python
# NOT EXECUTED HERE. orix 0.15.0 API (orix.io.load reads .ang, .ctf and supported HDF5
# variants by extension; .ang Euler angles are read as radians, .ctf as degrees).
from orix import io

xmap = io.load("sample.ang")              # CrystalMap
print(xmap.phases)                          # phase list with point groups
print(xmap.is_indexed.mean())               # indexing fraction
ori = xmap.orientations                     # Orientation objects with symmetry
```

```matlab
% NOT EXECUTED HERE. MTEX 7.x import with an explicit EDAX reference-frame setting.
ebsd = EBSD.load('sample.ang', 'setting', 2);   % MTEX assumes setting 2 for .ang and reports it
disp(ebsd.EulerCorrection)                        % record the applied correction
```

**Verification checklist** (record each item):

- step size and grid type (square or hexagonal);
- phases and crystal symmetries;
- Euler units and convention;
- frame correction applied;
- indexing fraction per phase;
- quality-metric distributions.

**Frame check:** plot an inverse pole figure map with a known sample direction. Verify against a feature of known geometry, e.g. rolling-direction texture or elongated grains along a known axis.

### Workflow 2: Orientation mathematics and disorientation

```python
# Execution-verified (numpy 2.5.2): symmetry-equivalent orientations give 0 deg; a 60 deg
# <111> rotation gives 60.000 deg; 2000 random pairs give a maximum of 61.6 deg (cubic
# theoretical maximum 62.8 deg).
import itertools
import numpy as np


def bunge_matrix(phi1, Phi, phi2):
    """Bunge ZXZ passive rotation g (sample frame -> crystal frame), angles in radians."""
    c1, s1, c, s, c2, s2 = np.cos(phi1), np.sin(phi1), np.cos(Phi), np.sin(Phi), np.cos(phi2), np.sin(phi2)
    return np.array([[c1 * c2 - s1 * s2 * c, s1 * c2 + c1 * s2 * c, s2 * s],
                     [-c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s],
                     [s1 * s, -c1 * s, c]])


def cubic_symmetry():
    """24 proper rotations of the cubic point group."""
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (p, sgn) in enumerate(zip(perm, signs)):
                M[i, p] = sgn
            if np.isclose(np.linalg.det(M), 1.0):
                ops.append(M)
    return np.array(ops)


CUBIC = cubic_symmetry()


def disorientation_deg(g1, g2, sym=CUBIC):
    """Minimum rotation angle between two orientations over crystal symmetry."""
    tr = np.einsum("kii->k", sym @ (g2 @ g1.T))
    return float(np.degrees(np.arccos(np.clip((tr.max() - 1) / 2, -1, 1))))
```

For non-cubic phases, use the correct point group. orix and MTEX provide all of them; do not reuse cubic operators.

### Workflow 3: Grain segmentation with threshold sensitivity

```python
# Execution-verified (numpy 2.5.2): synthetic 40x40 map, 3 grains with 0.7 deg orientation
# noise and 5% non-indexed points -> 5 deg threshold recovers 3 grains (1 tiny fragment
# rejected); 0.5 deg threshold shatters the map into 50 grains plus 769 rejected fragments.
import numpy as np


def segment_grains(g_map, indexed, threshold_deg, sym=CUBIC):
    """Union-find over 4-neighbours of indexed pixels; non-indexed pixels stay -1."""
    ny, nx = indexed.shape
    parent = np.arange(ny * nx)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y in range(ny):
        for x in range(nx):
            if not indexed[y, x]:
                continue
            for yy, xx in ((y, x + 1), (y + 1, x)):
                if yy < ny and xx < nx and indexed[yy, xx]:
                    if disorientation_deg(g_map[y, x], g_map[yy, xx], sym) < threshold_deg:
                        a, b = find(y * nx + x), find(yy * nx + xx)
                        if a != b:
                            parent[b] = a
    roots = np.array([find(i) for i in range(ny * nx)]).reshape(ny, nx)
    labels = np.full((ny, nx), -1)
    _, inv = np.unique(roots[indexed], return_inverse=True)
    labels[indexed] = inv
    return labels


def grain_table(labels, step_um, min_pixels=5):
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    keep = counts >= min_pixels
    area = counts[keep] * step_um**2
    return {"n_grains": int(keep.sum()), "n_rejected_small": int((~keep).sum()),
            "ecd_um": 2 * np.sqrt(area / np.pi)}
```

**Production tools:**

- **MTEX:** `[grains, ebsd] = calcGrains(ebsd, 'angle', 10*degree, 'minPixel', 2, 'alpha', 3.7)`, with options for low/high-angle thresholds, per-phase thresholds, and clustering methods (`'mcl'`, `'fmc'`).
- **DREAM3D-NX:** `EBSDSegmentFeaturesFilter` ("Segment Features (Misorientation)").
- **orix:** loads and analyzes orientations but provides no grain segmentation. Its clustering tutorials use scikit-learn.

**Sensitivity:** repeat with at least three thresholds (e.g. 2°, 5°, 15°). Report grain count, mean equivalent-circle diameter, and boundary density for each.

### Workflow 4: Cleanup with an audit trail

1. **Mask unreliable points** by quality metric, using a threshold justified from the quality histogram.
2. **Denoise orientations only if needed:**
   - MTEX recommends `splineFilter` (the default of `smooth`) or `l1TVFilter`, which preserves subgrain boundaries.
   - Record the filter and its parameters.
3. **Fill non-indexed points:** use `fill`, or `smooth(..., 'fill', grains)`, only within grains, never across boundaries. Report the filled fraction.
4. **Remove tiny grains** with a stated pixel minimum, tied to the step size and the feature of interest.
5. **Compare cleaned against raw:** grain counts, size distribution, misorientation distribution, and texture. If cleaning changes conclusions, the data are insufficient for them.

### Workflow 5: Export to simulations

**Phase-field:**

- Map grain IDs onto a limited set of order parameters so that neighbouring grains never share one. Second-neighbour separation reduces artificial coalescence when grains move.
- Assign orientation-dependent properties (mobility, energy anisotropy) per grain.

```python
# Execution-verified (numpy 2.5.2): 60-grain Voronoi map -> 6 order parameters with
# first-neighbour separation, 11 with second-neighbour separation, zero neighbour clashes.
import numpy as np


def grain_adjacency(labels):
    pairs = set()
    for a, b in ((labels[:, 1:], labels[:, :-1]), (labels[1:, :], labels[:-1, :])):
        m = (a != b) & (a >= 0) & (b >= 0)
        for u, v in zip(a[m].ravel(), b[m].ravel()):
            pairs.add((int(min(u, v)), int(max(u, v))))
    return pairs


def color_grains(labels, min_separation=1):
    adj = {}
    for u, v in grain_adjacency(labels):
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    grains = sorted(set(np.unique(labels[labels >= 0])), key=lambda g: -len(adj.get(g, ())))
    color = {}
    for g in grains:
        blocked = set(adj.get(g, ()))
        if min_separation >= 2:
            for n in list(blocked):
                blocked |= adj.get(n, set())
        used = {color[n] for n in blocked if n in color}
        c = 0
        while c in used:
            c += 1
        color[g] = c
    return color
```

**Crystal plasticity (DAMASK 3.1):**

- Grid geometry: `damask.GeomGrid.load_DREAM3D(...)` or `damask.GeomGrid.from_table(table, coordinates, labels)`.
- Material configuration: `damask.ConfigMaterial.from_table(...)` or `ConfigMaterial.load_DREAM3D(...)`.
- EDAX data: read with `damask.Table.load_ang(fname)`. Its docstring labels positions "in meters", so verify the units against the file (often µm).
- DREAM3D-NX has no DAMASK writer. Export a `.dream3d` file and read it on the DAMASK side.
- DREAM3D-NX can write Abaqus meshes (`WriteAbaqusHexahedronFilter`) and crystal-plasticity decks.

**Mandatory checks after export:**

- grain count and areas match the reconstruction;
- orientations round-trip (disorientation ≈ 0) through the target code's convention;
- units (µm versus m) are correct;
- non-indexed regions are handled explicitly (assigned a phase, filled, or masked).

### Workflow 6: Synthetic versus reconstructed microstructures

- **Synthetic generation** (Voronoi/Laguerre, DREAM3D-NX statistics, DAMASK seeds) matches distributions, not the specific measured microstructure. Use it for statistical studies and representative-volume ensembles.
- **Measured maps** are single realizations. Results from one map carry realization uncertainty; use several maps or locations.
- **Report the statistical match:** compare grain-size distributions, aspect ratios, neighbour counts, texture, and misorientation distributions. Use two-sample tests or distance metrics, not visual similarity.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Reference-frame mismatch | Texture rotated or mirrored; wrong anisotropy in simulations | Vendor/software frame conventions mixed | IPF map vs known sample direction; round-trip test | Apply documented frame correction at import |
| Degrees/radians confusion | Orientations nonsensical | .ctf degrees vs .ang radians | Check Euler ranges | Convert explicitly; assert ranges |
| Wrong symmetry | Spurious high-angle boundaries inside grains | Point group missing or wrong | Misorientation histogram vs theory | Assign correct phase symmetry |
| Threshold-driven results | Grain counts change strongly with threshold | Threshold within the orientation-gradient scale | Threshold sensitivity sweep | Report sensitivity; choose physically justified threshold |
| Over-cleaning | Clean maps with grains not supported by data | Aggressive fill/smoothing/dilation | Fraction of modified points; raw vs cleaned statistics | Limit cleanup; report audit trail |
| Small-grain noise | Many tiny grains | Noise or mis-indexing | Size histogram at small end | Min-size filter tied to step size |
| Twin treatment inconsistency | Grain sizes inconsistent across studies | Twins merged or separated without stating | Σ3 boundary fraction | State twin policy; report both |
| 2D-to-3D overreach | 3D simulations with wrong grain topology | Single section used as 3D input | Compare with 3D data or stereology | 3D characterization or matched synthetic 3D |
| Unit error in export | Grains 10^6× too large/small | µm vs m in positions | Check domain size after export | Assert units at export |
| Merged phases | Wrong phase fractions | Similar patterns indexed as one phase | EDS or diffraction cross-check | Combine chemistry with EBSD |

## Best Practices

- Record the full reconstruction recipe: frame correction, Euler convention, units, symmetry, quality thresholds, filters, segmentation threshold, minimum size, and twin policy.
- Verify reference frames with a known physical feature before any texture or simulation use.
- Run threshold sensitivity, and report how grain statistics change.
- Keep raw data, and report the fraction of points altered by cleanup.
- Round-trip orientations through every export and check disorientation ≈ 0.
- Do not use a single 2D section as a 3D microstructure without stating the assumptions.
- Prefer several maps or locations to quantify realization variability.

## Integration with Other Skills

- **[crystal-plasticity-workflow](../../continuum-modeling/crystal-plasticity-workflow/SKILL.md):** Consumes reconstructed grains and orientations; shares orientation-convention checks.
- **[rve-homogenization-workflow](../../continuum-modeling/rve-homogenization-workflow/SKILL.md):** Uses EBSD-based or statistically matched microstructures as representative volumes.
- **[phase-field-workflow](../phase-field-workflow/SKILL.md):** Uses reconstructed grain maps as initial conditions via order-parameter assignment.
- **[calphad-phase-field-coupling](../calphad-phase-field-coupling/SKILL.md):** Combines measured phase maps with thermodynamic data for quantitative microstructure evolution.
- **[neural-microstructure-validation](../neural-microstructure-validation/SKILL.md):** Grain matching and size-distribution metrics applicable to measured-versus-simulated comparisons.
- **[xrd-rietveld-workflow](../../scientific-data/xrd-rietveld-workflow/SKILL.md):** Bulk phase fractions and texture from diffraction complement local EBSD statistics.
- **[scientific-visualization](../../scientific-data/scientific-visualization/SKILL.md):** IPF maps, pole figures, and distribution plots with reproducible conventions.

## Key References

1. Bachmann, F., Hielscher, R., & Schaeben, H. (2011). *Grain detection from 2d and 3d EBSD data—Specification of the MTEX algorithm.* Ultramicroscopy, 111, 1720-1733. https://doi.org/10.1016/j.ultramic.2011.08.002
2. Bachmann, F., Hielscher, R., & Schaeben, H. (2010). *Texture Analysis with MTEX – Free and Open Source Software Toolbox.* Solid State Phenomena, 160, 63-68. https://doi.org/10.4028/www.scientific.net/SSP.160.63
3. Rowenhorst, D., Rollett, A. D., Rohrer, G. S., Groeber, M., Jackson, M., Konijnenberg, P. J., & De Graef, M. (2015). *Consistent representations of and conversions between 3D rotations.* Modelling and Simulation in Materials Science and Engineering, 23, 083501. https://doi.org/10.1088/0965-0393/23/8/083501
4. Groeber, M. A., & Jackson, M. A. (2014). *DREAM.3D: A Digital Representation Environment for the Analysis of Microstructure in 3D.* Integrating Materials and Manufacturing Innovation, 3, 56-72. https://doi.org/10.1186/2193-9772-3-5
5. Johnstone, D. N., Martineau, B. H., Crout, P., Midgley, P. A., & Eggeman, A. S. (2020). *Density-based clustering of crystal (mis)orientations and the orix Python library.* Journal of Applied Crystallography, 53, 1293-1298. https://doi.org/10.1107/S1600576720011103
6. Schwartz, A. J., Kumar, M., Adams, B. L., & Field, D. P. (Eds.) (2009). *Electron Backscatter Diffraction in Materials Science* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-88136-2
7. Roters, F., et al. (2019). *DAMASK – The Düsseldorf Advanced Material Simulation Kit for modeling multi-physics crystal plasticity, thermal, and damage phenomena from the single crystal up to the component scale.* Computational Materials Science, 158, 420-478. https://doi.org/10.1016/j.commatsci.2018.04.030
