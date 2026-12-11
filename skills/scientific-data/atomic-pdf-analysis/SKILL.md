---
name: atomic-pdf-analysis
domain: scientific-data
maturity: draft
tools:
  - DiffPy-CMI
  - diffpy.srreal
  - PDFgetX3
  - numpy
  - scipy
tested_versions:
  # Documented, not execution-verified here: diffpy.structure 3.5.1, diffpy.srreal 1.5.1,
  # diffpy.srfit 3.4.0 (its pdf subpackage is deprecated in favour of diffpy.cmipdf 0.1.1),
  # diffpy.cmi 3.2.0. PDFgetX3 requires a licence (free for open academic research).
  diffpy.srreal: "unknown"
  # Execution-verified: G(r) from periodic structures, coordination numbers, sine
  # transforms with finite Qmax, and g(r) -> G(r) conversion (Workflows 1-4) ran with
  # these versions (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
requires_gpu: false
estimated_runtime: minutes-to-hours
---

# Atomic Pair Distribution Function Analysis

## Description

This skill covers total-scattering atomic pair distribution function (PDF) analysis for local-structure validation. It includes:

- the structure function S(Q), reduced structure function F(Q), and the PDF G(r);
- Fourier transformation and Q-range choice, termination effects, background and normalization, and instrumental damping;
- local atomic correlations and short-range order;
- amorphous, disordered, and nanocrystalline materials;
- real-space structural refinement with DiffPy;
- comparison with MD, DFT, and ML-potential structures, and the distinction between an experimental PDF and a simulation radial distribution function;
- parameter identifiability and uncertainty.

Invoke it when Bragg diffraction cannot resolve the structural question: disorder, local distortions, nanoparticles, glasses, or validation of simulated local structure.

## Domain Context

**What total scattering measures.** It records both Bragg peaks and diffuse scattering. After corrections and normalization this gives the total-scattering structure function S(Q). The reduced structure function F(Q) = Q[S(Q) − 1] is Fourier transformed to the reduced PDF:

  G(r) = (2/π) ∫_{Qmin}^{Qmax} Q[S(Q) − 1] sin(Qr) dQ,

which for an ideal measurement equals G(r) = 4πr[ρ(r) − ρ₀]. Here ρ(r) is the atomic pair density and ρ₀ the average number density. (Equations as given, for example, in the PDFgetX3 paper and Masadeh et al. 2007; full derivations in Egami & Billinge.)

**Interpreting G(r):**

- Peaks sit at interatomic distances, so the PDF probes local order directly, without assuming periodicity.
- Peak areas relate to coordination numbers weighted by scattering factors.
- For X-rays, the weights are products of Q-dependent atomic form factors, so pairs involving light elements contribute little. Neutron weights differ.

**Experimental limits:**

- **Finite Qmax.** It produces termination ripples and broadens peaks. Higher Qmax improves real-space resolution. The Nyquist sampling interval of G(r) is π/Qmax (Farrow et al. 2011); sampling more coarsely loses information.
- **Background and normalization.** Container, air, Compton and fluorescence contributions, and normalization errors produce low-r artifacts below the shortest physical distance. These signal processing problems, not structure.
- **Instrument resolution.** It damps G(r) at high r. This is modelled by Qdamp (and Qbroad) in PDFgui/DiffPy and must be calibrated on a standard (e.g. Ni or Si) measured in the same setup.

**PDF versus a simulation radial distribution function.**

- A simulation RDF g(r) is computed directly from atomic positions. It contains no Q truncation, no instrumental damping, and no scattering-factor weighting.
- The relation is G(r) = 4πρ₀r[g(r) − 1], and only for a single-component system with uniform weights.
- To compare with experiment, compute the partial g_ij(r) from MD, DFT, or ML-potential structures, weight by the experimental scattering factors, and convolve with the same Qmax and damping (or transform the simulated F(Q) with the experimental Q range). Comparing a raw MD g(r) directly with an experimental G(r) is a category error.

## When to Use This Skill

- Use when samples are nanocrystalline, amorphous, glassy, or strongly disordered, so Bragg analysis is insufficient.
- Use when testing local distortions, short-range ordering, or cation/vacancy correlations hidden in an average structure.
- Use when validating MD, DFT, or ML-potential structural models (especially for liquids, glasses, defected or doped systems) against experiment.
- Use when distinguishing ordered predicted structures from disordered experimental realizations.
- Use when refining nanoparticle size and shape or local-structure models in real space.

## When Not to Use This Skill

- **When only phase identification or lattice parameters of well-crystallized phases are needed.** XRD/Rietveld is simpler.
- **When data were collected without sufficient Q range or counting statistics.** Low-Qmax laboratory data limit resolution and invite over-interpretation.
- **When the composition is uncertain.** Normalization depends on it, and errors propagate into peak heights and coordination numbers.
- **When separating contributions from atoms with similar scattering power by X-rays alone.** Consider neutrons, anomalous scattering, or EXAFS.

## Core Concepts

- **S(Q), F(Q), G(r):** The normalized total-scattering function, the reduced structure function Q[S(Q) − 1], and its sine transform. Conventions differ among codes and communities; check which function and normalization a tool reports (Keen 2001).
- **Number density ρ₀:** Sets the −4πrρ₀ baseline of G(r) at low r. An error in it tilts the baseline.
- **Qmax / Qmin:** Qmax sets real-space resolution and ripple amplitude. Qmin and small-angle scattering affect nanoparticle and long-range signals.
- **Termination ripples:** Oscillations from truncating the transform, with period ~2π/Qmax. They can mimic or mask weak features.
- **Instrumental damping (Qdamp, Qbroad):** Calibrated on standards, then fixed when refining samples.
- **Correlated motion (delta1/delta2):** Sharpening of near-neighbour peaks from correlated vibrations. Without it, refined displacement parameters are biased.
- **Real-space refinement:** Fitting a structural model's computed G(r) to data over an r-range (PDFgui, DiffPy-CMI). The r-range choice determines which length scale is tested.
- **Partial PDFs and weighting:** Each atom pair contributes with scattering-factor weights. X-ray and neutron weightings differ.

## Key Workflows

### Workflow 1: Compute G(r) for a structural model

```python
# Execution-verified (numpy 2.5.2): FCC Ni (a = 3.524 A), Gaussian broadening 0.06 A -> first
# peak at 2.490 A (ideal 2.492) with coordination number 12.00.
import itertools
import numpy as np


def pair_distances(lattice, frac, rmax):
    L = np.asarray(lattice, float)
    cart = np.asarray(frac, float) @ L
    nrep = [int(np.ceil(rmax / np.linalg.norm(L[i]))) + 1 for i in range(3)]
    shifts = np.array(list(itertools.product(*[range(-n, n + 1) for n in nrep]))) @ L
    allpos = (cart[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    d = np.linalg.norm(cart[:, None, :] - allpos[None, :, :], axis=-1).ravel()
    return d[(d > 1e-8) & (d <= rmax)]


def pdf_from_structure(lattice, frac, r, sigma=0.05):
    """Monatomic G(r) = R(r)/r - 4 pi r rho0 with Gaussian-broadened pair delta functions.
    Multi-element materials need scattering-factor-weighted partial sums."""
    L = np.asarray(lattice, float)
    rho0 = len(frac) / abs(np.linalg.det(L))
    Rr = np.zeros_like(r)
    for dj in pair_distances(L, frac, r.max() + 5 * sigma):
        Rr += np.exp(-0.5 * ((r - dj) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    Rr /= len(frac)
    return Rr / np.maximum(r, 1e-12) - 4 * np.pi * r * rho0, rho0
```

For multi-element or production calculations, use DiffPy:

```python
# NOT EXECUTED HERE. diffpy.structure 3.5.1 and diffpy.srreal 1.5.1 APIs.
from diffpy.structure import load_structure
from diffpy.srreal.pdfcalculator import PDFCalculator

stru = load_structure("candidate.cif")
pc = PDFCalculator(qmax=25.0, rmin=1.0, rmax=30.0, rstep=0.01, qdamp=0.04, qbroad=0.0)
r, g = pc(stru)
```

### Workflow 2: Q-range, termination, and resolution

```python
# Execution-verified (numpy 2.5.2): Ni model G(r) -> F(Q) -> G(r) back-transformed with
# Qmax = 12 / 20 / 35 1/A gives low-r ripple std 0.91 / 0.71 / 0.32 and first-peak FWHM
# 0.30 / 0.19 / 0.13 A (Nyquist dr = pi/Qmax = 0.26 / 0.16 / 0.09 A).
import numpy as np


def G_to_F(r, G, Q):
    """F(Q) = Q[S(Q)-1] = integral of G(r) sin(Qr) dr."""
    return np.sin(np.outer(Q, r)) @ G * (r[1] - r[0])


def F_to_G(Q, F, r):
    """G(r) = (2/pi) integral_0^Qmax F(Q) sin(Qr) dQ."""
    return (2 / np.pi) * np.sin(np.outer(r, Q)) @ F * (Q[1] - Q[0])
```

Practice:

- Choose Qmax as high as statistics allow. Check stability of features by transforming with several Qmax values: real features persist, ripples move with Qmax.
- Sample G(r) no more coarsely than π/Qmax.
- When comparing models with data, apply the *same* Qmax, damping, and r-grid to the model.

### Workflow 3: Data reduction checks

1. Measure the sample, empty container, and background with identical geometry. Record wavelength or energy, detector distance, and calibrant.
2. Reduce with PDFgetX3/N3 or equivalent. Use a correct composition; normalization depends on it.
3. **Low-r check:** below the shortest physically possible distance, G(r) should follow the −4πrρ₀ line within noise. Large deviations signal background, normalization, or composition errors.
4. Refine instrumental Qdamp and Qbroad on a crystalline standard (Ni, Si) measured in the same configuration, then fix them for samples.
5. Record all reduction parameters: Qmin, Qmax, the polynomial or background settings, and the software version.

### Workflow 4: Compare simulations (MD, DFT, ML potentials) with experiment

```python
# Execution-verified (numpy 2.5.2): for an ideal-gas-like g(r) = 1 the conversion gives
# G(r) = 0 everywhere; the crystalline Ni model keeps G(r) amplitude ~11.8 at 10-20 A versus
# ~1.7 for a random-position model of the same density (loss of long-range order).
import numpy as np


def g_to_G(r, g, rho0):
    """Simulation pair-correlation g(r) -> G(r) = 4 pi rho0 r [g(r) - 1] (single species or
    pre-weighted total g)."""
    return 4 * np.pi * rho0 * r * (np.asarray(g) - 1)
```

Protocol:

1. From MD/DFT/MLIP trajectories, compute partial g_ij(r) over equilibrated frames (see md-analysis).
2. Combine the partials with X-ray or neutron weights for the sample composition.
3. Convert to F(Q), multiply by the experimental Q window and damping, and transform back. Alternatively compute G(r) from snapshots with DiffPy using experimental Qmax and Qdamp.
4. Compare over r-ranges matching the question:
   - first shells, for bonding and coordination;
   - medium range (5–20 Å), for ordering;
   - long range, for crystallinity and particle size.
5. Report R_w per r-range, not one global number.

### Workflow 5: Real-space refinement and identifiability

```python
# NOT EXECUTED HERE. diffpy.srfit 3.4 snake_case API; diffpy.srfit.pdf imports raise a
# DeprecationWarning pointing to diffpy.cmipdf. Pin versions and follow the current example.
from diffpy.srfit.fitbase import FitContribution, FitRecipe, FitResults, Profile
from diffpy.srfit.pdf import PDFGenerator, PDFParser
from diffpy.structure import load_structure

parser = PDFParser(); parser.parse_file("sample.gr")
profile = Profile(); profile.load_parsed_data(parser); profile.set_calculation_range(xmin=1.5, xmax=20)
gen = PDFGenerator("G"); gen.set_structure(load_structure("model.cif"))
contribution = FitContribution("pdf"); contribution.add_profile_generator(gen)
contribution.set_profile(profile, xname="r")
recipe = FitRecipe(); recipe.add_contribution(contribution)
recipe.add_variable(gen.scale, 1.0)
recipe.add_variable(gen.delta2, 2.0)
# then lattice / ADP variables constrained by space group; optimize; FitResults(recipe).print_results()
```

Identifiability:

- **Scale and displacement parameters** correlate. Fix Qdamp from a standard.
- **delta1/delta2** trade off with near-neighbour displacement parameters.
- **Nanoparticles:** particle size (spherical-envelope diameter) correlates with Qdamp.
- **Competing local models** (ordered, distorted, cluster) can fit similarly over short r-ranges. Fit several r-ranges and report all candidate models with their R_w.
- **Report** parameter correlations and uncertainties, and the data processing choices that affect them.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Termination ripples read as structure | Weak peaks that move with Qmax | Finite Qmax | Re-transform with different Qmax | Interpret only Qmax-stable features |
| Bad normalization/composition | Tilted baseline; wrong peak heights | Composition or density error | Low-r region vs −4πrρ₀ | Correct composition; re-reduce |
| Background subtraction errors | Spurious low-r peaks | Container/air scattering mis-scaled | Peaks below shortest bond | Re-measure/scale background |
| Instrument damping not calibrated | Peak widths/heights mis-refined | Qdamp refined on sample | Standard refinement | Fix Qdamp/Qbroad from standard |
| MD g(r) compared to experimental G(r) | Apparent disagreement or agreement | Missing weighting/Q truncation | Apply experimental Q window to simulation | Compute comparable G(r) |
| Correlated parameters | Large uncertainties; unstable fits | Scale/ADP/delta correlations | Correlation matrix | Constraints; fix calibrated parameters |
| Single-range fit overinterpreted | Model "fits" but fails other ranges | Local vs average structure differ | Fit multiple r-ranges | Report range-dependent models |
| Undersampled G(r) | Lost resolution, biased fits | Grid coarser than π/Qmax | Compare grids | Sample at ≤ π/Qmax |
| Light elements invisible | Model insensitive to O/H positions | X-ray weighting | Compute partial contributions | Neutron data; complementary methods |

## Best Practices

- Calibrate instrument parameters on a standard measured in the same configuration, and fix them for samples.
- Check the low-r region against −4πrρ₀ as a reduction quality gate.
- Interpret only features stable across reasonable Qmax choices.
- Compare simulations through the same Q window, damping, and scattering weights as the experiment.
- Fit several r-ranges, and report local versus average structure explicitly.
- Report reduction parameters, composition, density, software versions, and parameter correlations.
- Use PDF together with XRD/Rietveld: average and local structure answer different questions.

## Integration with Other Skills

- **[xrd-rietveld-workflow](../xrd-rietveld-workflow/SKILL.md):** Average crystal structure and phase content that the PDF complements with local structure.
- **[md-analysis](../../atomistic-md/md-analysis/SKILL.md):** Partial radial distribution functions and trajectory averaging for model PDFs.
- **[mlp-validation](../../ml-interatomic-potentials/mlp-validation/SKILL.md):** Structural validation of ML potentials, where PDF comparison is an experimental benchmark.
- **[crystal-candidate-validation](../../generative-matter/crystal-candidate-validation/SKILL.md):** Distinguishing ordered predictions from disordered experimental realizations.
- **[pymatgen-analysis](../pymatgen-analysis/SKILL.md):** Structure handling for model generation and conversion.
- **[scientific-visualization](../scientific-visualization/SKILL.md):** Data, model, and difference plots over multiple r-ranges.

## Key References

1. Egami, T., & Billinge, S. J. L. (2012). *Underneath the Bragg Peaks: Structural Analysis of Complex Materials* (2nd ed.). Pergamon/Elsevier. https://doi.org/10.1016/C2010-0-66357-7
2. Juhás, P., Davis, T., Farrow, C. L., & Billinge, S. J. L. (2013). *PDFgetX3: a rapid and highly automatable program for processing powder diffraction data into total scattering pair distribution functions.* Journal of Applied Crystallography, 46, 560-566. https://doi.org/10.1107/S0021889813005190
3. Farrow, C. L., Juhas, P., Liu, J. W., Bryndin, D., Božin, E. S., Bloch, J., Proffen, T., & Billinge, S. J. L. (2007). *PDFfit2 and PDFgui: computer programs for studying nanostructure in crystals.* Journal of Physics: Condensed Matter, 19, 335219. https://doi.org/10.1088/0953-8984/19/33/335219
4. Keen, D. A. (2001). *A comparison of various commonly used correlation functions for describing total scattering.* Journal of Applied Crystallography, 34, 172-177. https://doi.org/10.1107/S0021889800019993
5. Juhás, P., Farrow, C. L., Yang, X., Knox, K. R., & Billinge, S. J. L. (2015). *Complex modeling: a strategy and software program for combining multiple information sources to solve ill posed structure and nanostructure inverse problems.* Acta Crystallographica A, 71, 562-568. https://doi.org/10.1107/S2053273315014473
6. Farrow, C. L., Shaw, M., Kim, H., Juhás, P., & Billinge, S. J. L. (2011). *Nyquist-Shannon sampling theorem applied to refinements of the atomic pair distribution function.* Physical Review B, 84, 134105. https://doi.org/10.1103/PhysRevB.84.134105
7. Billinge, S. J. L., & Kanatzidis, M. G. (2004). *Beyond crystallography: the study of disorder, nanocrystallinity and crystallographically challenged materials with pair distribution functions.* Chemical Communications, 749. https://doi.org/10.1039/b309577k
8. Masadeh, A. S., et al. (2007). *Quantitative size-dependent structure and strain determination of CdSe nanoparticles using atomic pair distribution function analysis.* Physical Review B, 76, 115413. https://doi.org/10.1103/PhysRevB.76.115413
