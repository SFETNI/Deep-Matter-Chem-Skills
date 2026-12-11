---
name: xrd-rietveld-workflow
domain: scientific-data
maturity: draft
tools:
  - GSAS-II
  - pymatgen
  - Profex/BGMN
  - numpy
  - scipy
tested_versions:
  # Documented, not execution-verified here: GSAS-II v5.11.2 (GSASIIscriptable; installed via
  # the GSAS2MAIN installer, not PyPI), pymatgen 2026.10.24 (XRDCalculator).
  GSAS-II: "unknown"
  pymatgen: "unknown"
  # Execution-verified: d-spacings, Bragg positions/absences, peak profiles, agreement indices
  # and the parameter-correlation study (Workflows 1, 3, 4) ran with these (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
requires_gpu: false
estimated_runtime: minutes-to-hours
---

# XRD and Rietveld Refinement

## Description

This skill covers powder X-ray diffraction for experimental crystal-structure and phase validation. It includes:

- Bragg's law, Miller indices, reciprocal space, structure factors, and systematic absences;
- simulated patterns and CIF validation;
- phase identification;
- instrumental and sample broadening, background, preferred orientation, and peak-shape functions;
- lattice parameters, phase fractions, crystallite size, and microstrain;
- Rietveld refinement strategy, parameter correlations, constraints, difference curves, and agreement indices;
- structural-model ambiguity and comparison of experimental patterns with DFT-relaxed or generated structures.

Invoke it when computational candidates must be checked against diffraction data, or when refined structural parameters are used downstream.

## Domain Context

**What the data are.** A powder pattern records intensity against 2θ (or Q). Peak positions follow Bragg's law, λ = 2 d_hkl sin θ, with d_hkl set by the lattice. Intensities follow from:

- the structure factor F_hkl = Σ_j f_j(Q) exp(2πi h·r_j) exp(−B_j sin²θ/λ²);
- multiplicity, Lorentz–polarization, absorption, and preferred orientation;
- the phase's scale factor.

Peak shapes combine instrumental broadening (often a Caglioti-type angular dependence) with sample broadening from crystallite size and microstrain.

**Rietveld refinement** (Rietveld 1969) fits the entire profile by least squares over all of these: lattice, atomic positions and displacement parameters, scale, profile, background, zero shift or sample displacement, and preferred orientation. Weight fractions of crystalline phases come from the refined scale factors (Hill & Howard 1987).

**What a good fit does and does not show.** Agreement indices such as R_wp, R_exp, and χ² = (R_wp/R_exp)² summarize the fit. Toby (2006) cautions against over-interpreting them: they depend on counting statistics and background, and a good fit does not prove a unique structure.

**Sources of ambiguity:**

- **Overlap and correlation.** Peaks overlap, and parameters correlate strongly. Lattice parameter correlates with zero shift and sample displacement; occupancy with displacement parameters; scale with absorption.
- **Indistinguishable models.** Different structural models (ordered versus disordered, near-symmetric distortions, wrong-but-close space groups) can fit comparably.
- **Amorphous and minor phases.** Amorphous content and minor phases near the detection limit are invisible to a crystalline-only model.
- **Remedies:** constraints, restraints, complementary data (neutron diffraction, PDF, EXAFS, microscopy), and physically reasonable bond lengths. Refinement guidelines are in McCusker et al. (1999).

**Comparing computational and experimental structures:**

- **Lattice offsets.** DFT-relaxed lattices carry functional-dependent offsets (PBE typically overestimates lattice parameters), and are often computed at 0 K without thermal expansion. Compare after accounting for this, rather than requiring peak-position agreement within instrumental precision. [EXPERT REVIEW NEEDED: functional- and material-specific lattice-offset expectations]
- **Ordering.** Generated or predicted structures are typically fully ordered. Experimental phases may be site-disordered, giving higher apparent symmetry and fewer superstructure reflections. This was the case for the experimentally realized MatterGen compound, and is a recurring issue in discovery claims.

## When to Use This Skill

- Use when identifying phases in synthesized samples and checking whether a predicted or generated structure is present.
- Use when refining lattice parameters, phase fractions, atomic positions, size, and strain from powder data.
- Use when simulating patterns from CIFs (DFT, generative models, databases) for comparison.
- Use when auditing a claimed structural match or quantitative phase analysis.
- Use when deciding whether diffraction alone can discriminate between candidate models, or complementary data are needed.

## When Not to Use This Skill

- **For local structure, disorder, or amorphous/nanoscale materials.** Bragg analysis averages over long-range order; use atomic PDF analysis.
- **For single-crystal data.** Use single-crystal refinement workflows.
- **For quantitative analysis without calibrated instrument parameters.** Size and strain from uncorrected peak widths are unreliable.
- **For light-element positions next to heavy elements from X-rays alone.** Consider neutron data.
- **To prove uniqueness of a structure from fit quality alone.**

## Core Concepts

- **Bragg's law and d-spacings:** d_hkl from the reciprocal metric. Peak positions constrain the lattice, and only weakly constrain atom positions.
- **Structure factor and absences:** Centering and glide/screw symmetry produce systematic absences (e.g. FCC: h, k, l all even or all odd). These are the first test of a proposed space group.
- **Scattering factors:** f(Q) decreases with angle. Constant-f approximations misrepresent relative intensities at high angle.
- **Profile function:** Pseudo-Voigt or Thompson–Cox–Hastings mixtures of Gaussian and Lorentzian components. Widths follow instrument functions such as Caglioti U, V, W, plus sample terms.
- **Size and strain:** Lorentzian broadening ∝ 1/cos θ (size, Scherrer-type) and ∝ tan θ (strain). Separation requires an instrument profile from a standard and peaks over a wide angular range (Langford & Wilson 1978).
- **Preferred orientation:** Texture changes relative intensities. A March–Dollase correction (Dollase 1986) is one model.
- **Agreement indices:** R_wp, R_exp, and χ². Inspect the difference curve as well, since systematic misfit matters more than the number.
- **Parameter correlation:** Off-diagonal elements of the normal-equation covariance matrix. High correlation means individual values are poorly determined.

## Key Workflows

### Workflow 1: Simulate patterns and check systematic absences

```python
# Execution-verified (numpy 2.5.2): Cu FCC, a = 3.615 A, Cu K-alpha1 1.5406 A -> (111)
# 43.32 deg, (200) 50.45, (220) 74.13, (311) 89.94; mixed-index reflections absent.
# Intensities use constant scattering factors: suitable for positions and absences only.
import itertools
import numpy as np


def d_spacings(lattice, hkl_max=6):
    recip = np.linalg.inv(np.asarray(lattice, float)).T      # rows = reciprocal vectors
    out = []
    for h, k, l in itertools.product(range(-hkl_max, hkl_max + 1), repeat=3):
        if (h, k, l) != (0, 0, 0):
            g = h * recip[0] + k * recip[1] + l * recip[2]
            out.append(((h, k, l), 1.0 / np.linalg.norm(g)))
    return out


def stick_pattern(lattice, frac, f_atom, wavelength=1.5406, two_theta_max=120.0, hkl_max=6):
    frac, f_atom = np.asarray(frac, float), np.asarray(f_atom, float)
    peaks = {}
    for hkl, d in d_spacings(lattice, hkl_max):
        s = wavelength / (2 * d)
        if s >= 1:
            continue
        I = abs(np.sum(f_atom * np.exp(2j * np.pi * frac @ np.array(hkl)))) ** 2
        tth = 2 * np.degrees(np.arcsin(s))
        if I < 1e-8 * np.sum(f_atom) ** 2 or tth > two_theta_max:
            continue                                             # absent or out of range
        p = peaks.setdefault(round(d, 6), {"d": d, "two_theta": tth, "I": 0.0, "mult": 0, "hkl": hkl})
        p["I"] += I
        p["mult"] += 1
    out = sorted(peaks.values(), key=lambda p: p["two_theta"])
    for p in out:
        th = np.radians(p["two_theta"] / 2)
        p["I"] *= (1 + np.cos(2 * th) ** 2) / (np.sin(th) ** 2 * np.cos(th))   # Lorentz-polarization
    imax = max(p["I"] for p in out)
    for p in out:
        p["I"] *= 100 / imax
    return out
```

For quantitative intensities, use a code with angle-dependent scattering factors:

```python
# NOT EXECUTED HERE. pymatgen 2026.10.24: XRDCalculator includes atomic scattering factors
# and the Lorentz-polarization factor; Debye-Waller only if provided; no peak profiles,
# absorption, preferred orientation or anomalous dispersion.
from pymatgen.core import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

s = Structure.from_file("candidate.cif")
pattern = XRDCalculator(wavelength="CuKa").get_pattern(s, scaled=True, two_theta_range=(10, 120))
# pattern.x (2theta), pattern.y (intensity), pattern.hkls, pattern.d_hkls
```

### Workflow 2: Phase identification and CIF validation

1. Validate CIFs before simulation:
   - occupancies sum to at most 1 per site;
   - no overlapping atoms;
   - space-group settings consistent;
   - reasonable displacement parameters;
   - charge balance where applicable.
2. Simulate all candidate phases: target, precursors, known competing phases from the chemical system, and common impurities and oxides.
3. Match peak positions first (allowing a zero shift and a small lattice scale), then relative intensities.
4. Unexplained peaks mean an incomplete phase list. Do not refine them away.
5. For computational candidates, scale the lattice to match before judging intensities. Then test whether ordered superstructure reflections are actually present. Their absence suggests a disordered variant.

### Workflow 3: Profile model and agreement indices

```python
# Execution-verified (numpy 2.5.2): simulating the true model with Poisson noise gives
# R_wp = 0.032, R_exp = 0.031, chi^2 = 1.03.
import numpy as np


def pseudo_voigt(x, x0, fwhm, eta):
    g = np.exp(-4 * np.log(2) * ((x - x0) / fwhm) ** 2)
    lor = 1 / (1 + 4 * ((x - x0) / fwhm) ** 2)
    return eta * lor + (1 - eta) * g


def caglioti_fwhm(two_theta, U, V, W):
    t = np.tan(np.radians(two_theta / 2))
    return np.sqrt(np.maximum(U * t**2 + V * t + W, 1e-12))


def profile(two_theta, peaks, U=0.01, V=-0.005, W=0.005, eta=0.5, zero=0.0, bkg=(20.0, 0.0)):
    y = bkg[0] + bkg[1] * two_theta
    for p in peaks:
        y = y + p["I"] * pseudo_voigt(two_theta, p["two_theta"] + zero,
                                      caglioti_fwhm(p["two_theta"], U, V, W), eta)
    return y


def agreement(y_obs, y_calc, n_params, weights=None):
    """R_wp, R_exp and chi^2 = (R_wp / R_exp)^2; weights default to 1/y_obs (Poisson)."""
    w = 1 / np.maximum(y_obs, 1) if weights is None else weights
    rwp = np.sqrt(np.sum(w * (y_obs - y_calc) ** 2) / np.sum(w * y_obs**2))
    rexp = np.sqrt((len(y_obs) - n_params) / np.sum(w * y_obs**2))
    return {"Rwp": float(rwp), "Rexp": float(rexp), "chi2": float((rwp / rexp) ** 2)}
```

Always plot observed, calculated, and difference curves.

- **χ² well below 1** suggests overestimated errors or overfitting.
- **χ² ≫ 1 with structured differences** suggests a missing phase or a profile or model error.
- Report R_wp alongside the background treatment, because a high background lowers R values artificially.

### Workflow 4: Refinement strategy and parameter correlations

```python
# Execution-verified (numpy 2.5.2, scipy 1.18.0): joint fit of lattice parameter, zero shift
# and scale to a synthetic Cu pattern. 40-55 deg (2 peaks): corr(a, zero) = +0.997 and
# a = 3.61463 +/- 0.00029; 30-140 deg: corr = +0.778 and a = 3.61499 +/- 0.00001 (true 3.615).
import numpy as np


def correlation_from_jacobian(J, residual_cost, n_obs):
    """Covariance and correlation matrix from a least-squares Jacobian (scipy least_squares:
    cost = 0.5 * sum(res^2))."""
    n_par = J.shape[1]
    cov = np.linalg.inv(J.T @ J) * (2 * residual_cost / max(n_obs - n_par, 1))
    sd = np.sqrt(np.diag(cov))
    return cov, cov / np.outer(sd, sd)
```

Refinement order (adapt per case; McCusker et al. 1999):

1. Scale and background.
2. Zero shift or sample displacement, then lattice parameters.
3. Peak profile, using the instrument profile from a standard (e.g. LaB₆ or Si), with sample size and strain terms on top.
4. Atomic coordinates.
5. Displacement parameters (constrained by element or site).
6. Occupancies only if justified, and never freely alongside displacement parameters.
7. Preferred orientation only if supported physically.

After each stage, inspect the correlation matrix:

- Correlations above about 0.9 mean the parameters are not separately determined.
- Fix one, constrain them, extend the angular range, or add an internal standard.

### Workflow 5: Rietveld refinement with GSAS-II scripting

```python
# NOT EXECUTED HERE. GSAS-II scripting API (GSASIIscriptable, v5.11.2 sources). GSAS-II is
# installed with the GSAS2MAIN installer; it is not on PyPI.
from GSASII import GSASIIscriptable as G2sc

gpx = G2sc.G2Project(newgpx="refine.gpx")
hist = gpx.add_powder_histogram("sample.xye", "instrument.instprm")
phase = gpx.add_phase("candidate.cif", phasename="candidate", histograms=[hist])
gpx.do_refinements([
    {"set": {"Background": {"type": "chebyschev-1", "no. coeffs": 6, "refine": True},
             "Sample Parameters": ["Scale"]}},
    {"set": {"Sample Parameters": ["DisplaceX"], "Cell": True}},
    {"set": {"Atoms": {"all": "X"}}},
])
print(hist.residuals)          # includes wR and per-phase R values
print(phase.get_cell())        # refined lattice
gpx.save()
```

- Use an instrument parameter file from a standard measured on the same instrument and configuration.
- Keep the project file, data, instrument file, and refinement sequence under version control.

### Workflow 6: Compare refined and computational structures

| Comparison | Method | Caution |
|---|---|---|
| Lattice parameters | Refined vs DFT/ML-relaxed, after expected functional offset and thermal expansion | Do not demand agreement within e.s.d.s |
| Space group | Systematic absences, superstructure peaks, symmetry analysis | Ordered prediction vs disordered sample |
| Atomic positions | Refined coordinates vs relaxed structure (symmetry-adapted) | Correlated parameters; light atoms |
| Phase fractions | Rietveld QPA vs expected yield | Amorphous fraction invisible; needs internal standard |
| Structural match | StructureMatcher on refined vs predicted CIF | Tolerances; disorder |

Record whether a candidate is (a) present as predicted, (b) present as a disordered or distorted variant, (c) absent, or (d) undetermined from the data.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Missing phase | Unindexed peaks; structured difference curve | Incomplete phase list | Search difference peaks against candidate list | Add phases; do not absorb into background |
| Zero shift/lattice correlation | Lattice parameter unstable between refinements | Narrow 2θ range; displacement | Correlation matrix (>0.9) | Wide range, internal standard, fix one parameter |
| Preferred orientation misread | Wrong intensities interpreted as structure change | Texture in sample | Compare different preparations; March–Dollase | Better preparation; refine PO only if physical |
| Size/strain without instrument correction | Implausible crystallite sizes | Instrumental broadening not removed | Refine standard first | Instrument profile from standard |
| Overfitting | χ² < 1, unphysical parameters | Too many free parameters | Parameter count vs information; bond lengths | Constraints/restraints; fewer parameters |
| Ordered model for disordered phase | Superstructure peaks missing or weak | Prediction is ordered; sample disordered | Check superstructure reflections | Refine disordered model; report discrepancy |
| R-factor overconfidence | Low R_wp claimed as proof | High background deflates R | Background-subtracted indices; difference plot | Report with difference curve and background |
| Amorphous content ignored | Phase fractions sum to 100% wrongly | Crystalline-only model | Internal standard | Spike with known standard |
| DFT lattice mismatch misinterpreted | Candidate wrongly rejected | Functional offset, 0 K | Compare scaled lattices | Account for expected offset and expansion |
| Constant-f intensities used quantitatively | Wrong relative intensities | Simplified simulation | Compare with full scattering-factor code | Use pymatgen/GSAS-II for intensities |

## Best Practices

- Calibrate instrument parameters with a standard before interpreting peak widths.
- Build the candidate phase list from chemistry, precursors, and competing phases before fitting.
- Refine in stages, inspecting the correlation matrix and difference curve after each.
- Report R_wp, R_exp, and χ², with the difference plot and background description.
- Never claim structural uniqueness from fit quality. Test alternative models and use complementary data.
- Compare computational structures after accounting for functional offsets and disorder.
- Archive raw data, instrument files, CIFs, and refinement scripts together.

## Integration with Other Skills

- **[crystal-candidate-validation](../../generative-matter/crystal-candidate-validation/SKILL.md):** Experimental confirmation step for computationally prioritized candidates.
- **[atomic-pdf-analysis](../atomic-pdf-analysis/SKILL.md):** Local structure and disorder that Bragg refinement cannot resolve; complementary total-scattering analysis.
- **[pymatgen-analysis](../pymatgen-analysis/SKILL.md):** Structure handling, symmetry analysis, matching, and diffraction simulation.
- **[mattergen-inverse-design](../../generative-matter/mattergen-inverse-design/SKILL.md):** Generated structures whose experimental realization requires diffraction evidence.
- **[materials-discovery-closed-loop](../../surrogate-active-learning/materials-discovery-closed-loop/SKILL.md):** Experimental-tier evidence in discovery campaigns.
- **[ebsd-microstructure-reconstruction](../../phase-field-microstructure/ebsd-microstructure-reconstruction/SKILL.md):** Local orientation and phase maps complementing bulk diffraction.
- **[reproducibility-workflow](../reproducibility-workflow/SKILL.md):** Versioning of data, instrument parameters, and refinement projects.

## Key References

1. Rietveld, H. M. (1969). *A profile refinement method for nuclear and magnetic structures.* Journal of Applied Crystallography, 2, 65-71. https://doi.org/10.1107/S0021889869006558
2. Toby, B. H., & Von Dreele, R. B. (2013). *GSAS-II: the genesis of a modern open-source all purpose crystallography software package.* Journal of Applied Crystallography, 46, 544-549. https://doi.org/10.1107/S0021889813003531
3. McCusker, L. B., Von Dreele, R. B., Cox, D. E., Louër, D., & Scardi, P. (1999). *Rietveld refinement guidelines.* Journal of Applied Crystallography, 32, 36-50. https://doi.org/10.1107/S0021889898009856
4. Toby, B. H. (2006). *R factors in Rietveld analysis: How good is good enough?* Powder Diffraction, 21, 67-70. https://doi.org/10.1154/1.2179804
5. Hill, R. J., & Howard, C. J. (1987). *Quantitative phase analysis from neutron powder diffraction data using the Rietveld method.* Journal of Applied Crystallography, 20, 467-474. https://doi.org/10.1107/S0021889887086199
6. Langford, J. I., & Wilson, A. J. C. (1978). *Scherrer after sixty years: A survey and some new results in the determination of crystallite size.* Journal of Applied Crystallography, 11, 102-113. https://doi.org/10.1107/S0021889878012844
7. Dollase, W. A. (1986). *Correction of intensities for preferred orientation in powder diffractometry: application of the March model.* Journal of Applied Crystallography, 19, 267-272. https://doi.org/10.1107/S0021889886089458
8. Doebelin, N., & Kleeberg, R. (2015). *Profex: a graphical user interface for the Rietveld refinement program BGMN.* Journal of Applied Crystallography, 48, 1573-1580. https://doi.org/10.1107/S1600576715014685
