---
name: crystal-candidate-validation
domain: generative-matter
maturity: draft
tools:
  - pymatgen
  - spglib
  - phonopy
  - ASE
  - numpy
  - scipy
tested_versions:
  # Execution-verified: the numpy geometry, overlap, Born-stability and ranking code
  # (Workflows 1, 6, 7) ran with these versions (Python 3.14).
  numpy: "2.5.2"
  scipy: "1.18.0"
  # pymatgen, spglib, phonopy and ASE code below is NOT execution-verified here;
  # APIs follow their public documentation. Pin and test before production use.
  pymatgen: "unknown"
requires_gpu: false
estimated_runtime: minutes-to-days
---

# Crystal Candidate Validation

## Description

This skill is a generator-agnostic protocol for taking hypothetical crystal structures (from MatterGen, DiffCSP, CDVAE, GNoME-style substitution or random search, or any other discovery method) to a short, DFT-prioritized list with explicit evidence levels. It covers:

- lattice and coordinate sanity, interatomic overlaps, and composition consistency;
- symmetry analysis with tolerance sweeps;
- structure matching, prototype identification, deduplication, and novelty against reference databases *and* the generator's training corpus;
- relaxation, functional-consistent formation energies, energy above hull, and decomposition products;
- metastability, mechanical and dynamical stability;
- disorder limitations and thermodynamic-condition dependence;
- synthesis-feasibility considerations and uncertainty-aware ranking.

Invoke it on any batch of generated or predicted crystals before spending DFT time or claiming a "new stable material".

## Domain Context

A generated crystal passes through several evidence levels. Each one answers a different question, and none implies the next:

1. **Structurally valid:** the lattice and coordinates are geometrically sensible.
2. **Unique and novel:** not a duplicate within the batch, not a known structure, not a training-set structure.
3. **ML-predicted low energy:** a universal potential or GNN says it is near the hull.
4. **DFT-verified stable or metastable:** relaxed and evaluated at a stated level of theory against a *consistent* hull.
5. **Dynamically and mechanically stable:** no imaginary phonons; Born criteria satisfied.
6. **Plausibly synthesizable:** chemistry, disorder, precursors, and conditions considered.
7. **Experimentally realized:** made and characterized.

Most generative-model papers report levels 1–4. Experimental validation (level 7) is rare and often contested.

**Lessons from published scrutiny:**

- **Ordering artifacts.** Cheetham & Seshadri (2024) examined GNoME entries and found many predicted ordered structures that place chemically similar cations (rare earths, Zr/Hf) on distinct sites. This is an artifact of 0 K DFT ignoring configurational entropy, and the known compounds in such systems are typically *disordered*, higher-symmetry phases.
- **A-Lab re-analysis.** The A-Lab paper's synthesis claims were re-analysed (Leeman et al. 2024). A 2026 Author Correction restated "novel" as new to the prediction platform and removed several reported successes.
- **MatterGen's experimental case.** MatterGen's synthesized TaCr₂O₆ was compositionally disordered, whereas the generated structure was ordered.

Validation must therefore include ordered-versus-disordered matching and chemical judgment, not only hull distance.

**Thermodynamic stability is reference-dependent:**

- E_hull is defined only relative to a specific set of competing phases computed with a *compatible* energy model: same functional, pseudopotentials, U values, and correction scheme (e.g. MP2020; MatterGen's evaluation also offers TRI2024).
- A candidate "on the hull" of an old database snapshot can be displaced by newer entries, including other candidates from the same campaign.
- E_hull is a 0 K, zero-pressure, ordered-phase quantity. Finite-temperature entropy, pressure, off-stoichiometry, and chemical-potential conditions (e.g. oxygen partial pressure) can change the conclusion.
- Known metastable compounds exist above the hull. How far above is acceptable is chemistry-dependent. [EXPERT REVIEW NEEDED: chemistry-specific E_hull acceptance windows; Sun et al. (2016) quantify the metastability distribution of known compounds by chemistry]

## When to Use This Skill

- Use when screening any batch of generated or enumerated crystal structures before DFT.
- Use when deciding which candidates deserve DFT relaxation, phonons, or elastic constants.
- Use when reporting novelty, stability, or "discovered material" counts from a generative or high-throughput campaign.
- Use when comparing generators on equal footing: same validity, uniqueness, novelty, and stability criteria, with the same reference data.
- Use when preparing candidates for experimental prioritization and judging synthesis plausibility.

## When Not to Use This Skill

- **For molecular, polymer, amorphous, or liquid systems.** The checks assume ordered periodic inorganic crystals.
- **For explicit defect or disorder modelling.** Use special quasirandom structures, cluster expansions, or supercell defect workflows. This protocol only *detects* where disorder is likely.
- **When an established phase is already known for the composition and the goal is property calculation.** Go straight to the property workflow.
- **When no compatible reference hull can be built.** Report formation energies only and state that stability could not be assessed.

## Core Concepts

- **Lattice validity:** Positive determinant (right-handed, non-degenerate cell), plausible volume per atom, and non-extreme angles. Generators can emit sheared or collapsed cells.
- **Minimum-image distance:** The shortest distance between atoms under periodic boundary conditions. Overlap screening compares it with sums of covalent or ionic radii; the threshold is a heuristic.
- **Symmetry tolerance:** spglib/pymatgen `symprec` (Å) and angle tolerance decide whether noisy generated coordinates are recognized as symmetric. Sweep the tolerance; a space group that changes with tolerance is a noise indicator, not a property.
- **Structure matching:** `StructureMatcher` tolerances (`ltol`, `stol`, `angle_tol`), primitive reduction, and volume scaling define "the same structure". Ordered-to-disordered matching (as in MatterGen's evaluation) treats an ordered candidate as matching a known disordered phase with compatible site occupancies.
- **Prototype:** The structure type, independent of chemistry. Many "novel" candidates are known prototypes with substituted elements, which is novelty of composition, not of structure type.
- **Novelty reference sets:** The external database snapshot (MP, OQMD, Alexandria, ICSD) *and* the generator's training corpus. Matching only against MP can label training-set structures as new.
- **Compatible energies:** Energies with the same functional and settings, combined with one correction scheme. Mixing raw and corrected energies, or PBE and r²SCAN, produces meaningless hulls.
- **Energy above hull (E_hull):** The energy per atom relative to the lowest-energy combination of competing phases at that composition. Its decomposition products are part of the result.
- **Dynamical stability:** No imaginary phonon modes across the Brillouin zone, at a converged supercell size. Small imaginary modes near Γ can be numerical.
- **Mechanical stability (Born):** The 6×6 elastic stiffness matrix must be positive definite.
- **Synthesizability:** Not determined by thermodynamics alone. Kinetic accessibility, precursor chemistry, competing phases, disorder, and processing conditions matter.

## Key Workflows

### Workflow 1: Structural sanity and overlap screening

**Inputs:** generated structures (lattice, fractional coordinates, species).
**Outputs:** pass/fail plus a reason for each check.
**Silent failures targeted:** left-handed or collapsed cells, atoms overlapping across periodic boundaries, and coordinates outside [0, 1) that hide duplicates.

```python
# Execution-verified (numpy 2.5.2): rocksalt MgO gives Mg-O = 2.106 A and passes; an O
# placed 0.08 A from Mg is flagged; wrap-around distances and a left-handed cell are detected.
import itertools
import numpy as np

# Covalent radii (Angstrom), Cordero et al. (2008) subset; extend for your chemistry.
COVALENT_RADIUS = {"H": 0.31, "Li": 1.28, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
                   "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05,
                   "Cl": 1.02, "K": 2.03, "Ca": 1.76, "Ti": 1.60, "Cr": 1.39, "Mn": 1.39,
                   "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ta": 1.70}


def lattice_checks(lattice, n_atoms, vpa_range=(5.0, 80.0), min_angle=20.0):
    L = np.asarray(lattice, float)                      # rows = lattice vectors (A)
    vol = float(np.linalg.det(L))
    a = np.linalg.norm(L, axis=1)
    cos = [L[1] @ L[2] / (a[1] * a[2]), L[0] @ L[2] / (a[0] * a[2]), L[0] @ L[1] / (a[0] * a[1])]
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    vpa = abs(vol) / n_atoms
    issues = []
    if vol <= 0:
        issues.append("non-positive determinant (left-handed or degenerate lattice)")
    if not vpa_range[0] <= vpa <= vpa_range[1]:
        issues.append(f"volume per atom {vpa:.2f} A^3 outside {vpa_range}")
    if ang.min() < min_angle or ang.max() > 180 - min_angle:
        issues.append(f"extreme cell angle(s) {np.round(ang, 1).tolist()}")
    return {"volume_per_atom": vpa, "angles": ang.tolist(), "issues": issues}


def min_image_distances(lattice, frac, n_img=1):
    """Pairwise minimum distances by explicit +/-n_img image search. Adequate for
    reasonably shaped cells; Niggli-reduce skewed cells first or use a neighbour list."""
    L = np.asarray(lattice, float)
    cart = (np.asarray(frac, float) % 1.0) @ L
    shifts = np.array(list(itertools.product(range(-n_img, n_img + 1), repeat=3)))
    d = cart[:, None, None, :] - cart[None, :, None, :] + (shifts @ L)[None, None]
    dist = np.linalg.norm(d, axis=-1)
    n = len(cart)
    dist[np.arange(n), np.arange(n), np.nonzero(np.all(shifts == 0, axis=1))[0][0]] = np.inf
    return dist.min(axis=2)


def overlap_check(lattice, frac, species, ratio_min=0.6):
    """Flag pairs closer than ratio_min * (r_i + r_j); ratio_min is a screening heuristic.
    Ionic compounds and hydrides may need ionic radii or element-specific limits."""
    D = min_image_distances(lattice, frac)
    r = np.array([COVALENT_RADIUS[s] for s in species])
    ratio = D / (r[:, None] + r[None, :])
    iu = np.triu_indices(len(species))
    bad = [(int(i), int(j), float(D[i, j])) for i, j in zip(*iu) if ratio[i, j] < ratio_min]
    return {"min_distance": float(D[iu].min()), "min_ratio": float(ratio[iu].min()), "overlaps": bad}
```

Also check:

- the composition matches what was requested (for composition- or chemical-system-conditioned generation);
- the atom count is within the generator's supported range (MatterGen was trained on cells with at most 20 atoms);
- elements excluded from training (MatterGen's model card lists noble gases, Tc, Pm, and Z > 84) are absent;
- charge balance is plausible where it applies, e.g. with pymatgen oxidation-state guessing. Intermetallics are exempt.

### Workflow 2: Symmetry, prototype, and deduplication

```python
# NOT EXECUTED HERE (pymatgen not installed in this environment); API per pymatgen docs.
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.analysis.prototypes import AflowPrototypeMatcher


def symmetry_profile(structure, tolerances=(0.01, 0.05, 0.1, 0.2)):
    """Space group across symprec values. A profile that jumps (e.g. P1 -> Fm-3m) means the
    generated coordinates are a noisy version of a higher-symmetry structure."""
    return {tol: SpacegroupAnalyzer(structure, symprec=tol).get_space_group_number()
            for tol in tolerances}


def deduplicate(structures, ltol=0.2, stol=0.3, angle_tol=5.0):
    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol,
                               primitive_cell=True, scale=True)
    groups = matcher.group_structures(structures)
    return [g[0] for g in groups], groups      # representatives, full groups


def prototype_label(structure):
    hits = AflowPrototypeMatcher().get_prototypes(structure)
    return hits[0]["tags"]["aflow"] if hits else None
```

Rules:

- Deduplicate *after* a cheap relaxation as well as before. Two noisy samples of the same structure may only match once relaxed.
- Record the matcher tolerances. Novelty and uniqueness rates depend on them strongly, so compare generators only at identical tolerances.
- A candidate with a known prototype is novel only in composition. Report prototype novelty separately from compositional novelty.

### Workflow 3: Novelty against databases and the training corpus

1. Assemble reference sets with snapshot dates:
   - the external databases (MP, OQMD, Alexandria, ICSD where licensed);
   - the generator's training data (e.g. MatterGen's Alex-MP-20; GNoME-derived data if a model was trained on it);
   - the campaign's own earlier candidates.
2. Match each candidate within its chemical system, using both ordered and ordered-to-disordered matching, the latter where disordered reference entries exist.
3. Classify each candidate as one of:
   - **known:** matches an experimental or database entry;
   - **training-set:** matches the generator's training data;
   - **known-prototype / new composition**;
   - **new prototype**.
4. Keep the matched reference identifiers. A later reviewer must be able to reproduce every novelty call.

**Silent failure:** novelty measured only against the external database the generator was *not* trained on. The generator may reproduce its own training data.

### Workflow 4: Relaxation and functional-consistent energetics

1. **Pre-relax** with a universal ML potential (e.g. MatterSim; see [mattersim-workflow](../../ml-interatomic-potentials/mattersim-workflow/SKILL.md)).
   - Record converged/not-converged status, the final maximum force, and the relaxation RMSD.
   - Large RMSD means the generated structure was far from a local minimum. Re-run the validity and symmetry checks on the relaxed structure.
2. **DFT-relax** the survivors with settings compatible with the reference hull: same functional, PAW set, U values, cutoff, and spin initialization.
   - The GNoME and MatterSim training data both used MP-style PBE(+U) settings.
   - Spin initialization matters: GNoME used only ferromagnetic initialization, a stated limitation for magnetic systems.
3. **Build the hull** from compatible entries only. The materials-databases-access skill provides a guarded phase-diagram workflow.

```python
# NOT EXECUTED HERE; pymatgen API per documentation.
from pymatgen.analysis.phase_diagram import PhaseDiagram


def stability_report(candidate_entry, reference_entries):
    """All entries must share one energy model and one correction scheme."""
    pd_ = PhaseDiagram(reference_entries + [candidate_entry])
    decomp, e_hull = pd_.get_decomp_and_e_above_hull(candidate_entry, allow_negative=True)
    return {
        "e_above_hull_eV_atom": float(e_hull),          # negative: candidate would extend hull
        "formation_energy_eV_atom": float(pd_.get_form_energy_per_atom(candidate_entry)),
        "decomposition": {e.composition.reduced_formula: float(f) for e, f in decomp.items()},
    }
```

- A negative E_hull means the candidate is *below* the current hull. Treat it as a hypothesis to confirm (stricter settings, other magnetic orderings) rather than a discovery.
- Re-evaluate all candidates on the hull updated with the campaign's own new stable phases, which can displace each other.

### Workflow 5: Dynamical, mechanical, and condition-dependent stability

**Phonons:**

- For candidates intended for real use, compute phonons by finite displacements (phonopy) on a converged supercell. See [dft-phonons](../../electronic-structure/dft-phonons/SKILL.md).
- ML-potential phonons are acceptable for triage only.
- Imaginary modes indicate a lower-symmetry or distorted structure. Follow the mode, re-relax, and re-evaluate E_hull before rejecting.

**Mechanical stability:** require a positive-definite elastic tensor.

```python
# Execution-verified (numpy 2.5.2): Cu (C11 = 168.4, C12 = 121.4, C44 = 75.4 GPa) is stable;
# C44 < 0 or C11 < C12 is detected as unstable.
import numpy as np


def born_stable(C_voigt_gpa, tol=1e-6):
    C = 0.5 * (np.asarray(C_voigt_gpa, float) + np.asarray(C_voigt_gpa, float).T)
    ev = np.linalg.eigvalsh(C)
    return bool(ev.min() > tol), ev
```

**Conditions:**

- For oxides, nitrides, hydrides, and compounds in contact with an environment, evaluate stability against the relevant chemical potential (grand-potential phase diagrams, oxygen partial pressure).
- Evaluate finite-temperature free energies (quasi-harmonic, configurational entropy) when competing phases differ in vibrational or configurational entropy.
- [EXPERT REVIEW NEEDED: when 0 K E_hull rankings are expected to invert at synthesis temperatures for a given chemistry]

### Workflow 6: Uncertainty-aware ranking

Rank by the probability of meeting the stability criterion, not by point predictions. Keep evidence levels in separate columns.

```python
# Execution-verified (scipy 1.18.0): mean 0.06, std 0.02, threshold 0.05 -> P = 0.309.
import numpy as np
from scipy.stats import norm


def prob_stable(e_hull_mean, e_hull_std, threshold=0.05):
    """P(E_hull <= threshold) under a Gaussian error model of the ML prediction.
    Use a std calibrated on DFT results for this chemistry, not the raw ensemble spread."""
    return norm.cdf((threshold - np.asarray(e_hull_mean)) / np.maximum(np.asarray(e_hull_std), 1e-12))
```

- Calibrate the ML E_hull error on candidates that later received DFT, per chemical family.
- ML formation energies can have small mean errors yet misclassify stability, because hull distances are small differences of large energies (Bartel et al. 2020).
- Matbench Discovery (Riebesell et al. 2025) evaluates models on classification of stability, not only on energy MAE.

### Workflow 7: Decision workflow from raw candidate to DFT-prioritized structure

| Stage | Check | Reject or flag when | Evidence level after passing |
|---|---|---|---|
| 0 | Parse, lattice, composition, atom count, element coverage | Degenerate cell; wrong composition; outside generator support | Parsed |
| 1 | Minimum-image overlaps | Any pair below the overlap threshold | Structurally valid |
| 2 | Symmetry tolerance sweep | Unstable space group (flag only) | Valid with symmetry profile |
| 3 | Deduplicate within batch (pre- and post-relaxation) | Matches an earlier candidate | Unique |
| 4 | Novelty vs databases and training corpus; prototype | Known or training-set structure (keep as "rediscovery") | Novel (composition and/or prototype) |
| 5 | ML pre-relax; ML E_hull with calibrated uncertainty | Not converged; large RMSD with symmetry change; low P(stable) | ML-screened |
| 6 | Disorder plausibility (similar cations on distinct sites) | Likely disordered ground state (flag for expert) | ML-screened, ordering flagged |
| 7 | DFT relax and static on a compatible hull | E_hull above chemistry-specific window | DFT-verified (stable or metastable) |
| 8 | Phonons, elastic Born criteria, condition dependence | Persistent imaginary modes; non-positive-definite C | Dynamically and mechanically stable |
| 9 | Synthesis considerations: precursors, competing phases, disorder | No plausible route (flag) | Prioritized for experiment |

Report counts at every stage, including failed DFT calculations. A "discovery" claim should state the stage reached.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Overlapping atoms across boundaries | DFT/MLIP blows up at step 0 | Distance check ignored periodic images | Minimum-image distance search | Use PBC-aware overlap check before relaxation |
| Noise-broken symmetry | Most candidates P1; space group jumps with tolerance | Generated coordinates are noisy | Symmetry tolerance sweep | Symmetrize after relaxation; report symmetry profile |
| Inflated novelty | High novelty rate but candidates are known phases | Novelty checked only against one database, or only ordered matching | Match against training corpus and disordered entries | Use full reference sets with ordered–disordered matching |
| Duplicates counted as discoveries | Many near-identical "new" structures | Deduplication only before relaxation or with tight tolerances | Re-deduplicate after relaxation | Group post-relaxation; record tolerances |
| Incompatible hull | E_hull values implausibly negative or positive | Mixed functionals, corrections, or raw/corrected energies | Audit entry provenance and correction scheme | One compatible energy model per hull |
| Stale hull | "Stable" candidates displaced later | Old database snapshot; campaign's own phases not included | Re-evaluate on updated hull | Recompute hull each round with all verified entries |
| Ordered artifact of disordered phase | Low-symmetry ordering of similar cations predicted stable | 0 K DFT ignores configurational entropy | Check for chemically similar cations on distinct sites; compare to known disordered phases | Flag for expert; model disorder (SQS/cluster expansion) |
| ML stability misclassification | Good energy MAE but poor hit rate | Hull distances are small differences | Calibrate ML E_hull vs DFT; classification metrics | Rank by calibrated probability; verify with DFT |
| Dynamical instability ignored | DFT-stable structure has imaginary modes | Phonons skipped | Converged phonon calculation | Follow modes, re-relax, re-evaluate E_hull |
| Magnetism mishandled | Wrong ground state for transition-metal compounds | Single ferromagnetic initialization | Test alternative magnetic orderings | Enumerate orderings for magnetic candidates |
| Thermodynamics equated with synthesis | Candidate on hull but not synthesizable | Kinetics, precursors, conditions not considered | Synthesis-route review | Report synthesis plausibility separately from stability |

## Best Practices

- Report counts and evidence level at every stage. Never collapse "generated", "ML-stable", "DFT-stable", and "synthesized" into one "discovered" number.
- Check novelty against the generator's training corpus and disordered experimental entries, not only one external database.
- Keep matcher tolerances, symmetry tolerances, database snapshot dates, and correction schemes in the provenance record.
- Build every hull from one compatible energy model. Recompute it each round including the campaign's own verified phases.
- Treat negative E_hull as a hypothesis requiring stricter settings and alternative magnetic orderings.
- Run phonons and elastic checks before experimental prioritization, and follow imaginary modes rather than discarding them blindly.
- Flag likely disorder (chemically similar cations on distinct sites) for expert review. Ordered 0 K ground states can be artifacts.
- Rank with calibrated uncertainties, and keep failed calculations in the dataset.

## Integration with Other Skills

- **[crystal-diffusion](../crystal-diffusion/SKILL.md):** General background on diffusion- and flow-based crystal generators whose outputs this protocol validates.
- **[mattergen-inverse-design](../mattergen-inverse-design/SKILL.md):** MatterGen-specific generation and evaluation; its candidates enter this workflow at stage 0.
- **[gnome-materials-discovery](../../surrogate-active-learning/gnome-materials-discovery/SKILL.md):** Substitution- and search-based candidates and GNN energy predictions feed stages 0–5.
- **[mattersim-workflow](../../ml-interatomic-potentials/mattersim-workflow/SKILL.md):** ML pre-relaxation and energy triage at stage 5.
- **[materials-discovery-closed-loop](../../surrogate-active-learning/materials-discovery-closed-loop/SKILL.md):** Uses this protocol as the validation gate of each discovery iteration.
- **[pymatgen-analysis](../../scientific-data/pymatgen-analysis/SKILL.md):** Structure parsing, symmetry, matching, and phase-diagram tools used throughout.
- **[materials-databases-access](../../scientific-data/materials-databases-access/SKILL.md):** Reference entries, snapshot provenance, and compatible-energy phase-diagram construction.
- **[high-throughput-dft](../../electronic-structure/high-throughput-dft/SKILL.md):** DFT relaxation and static calculations with consistent input sets at stage 7.
- **[dft-phonons](../../electronic-structure/dft-phonons/SKILL.md):** Converged phonon calculations and imaginary-mode diagnosis at stage 8.

## Key References

1. Ong, S. P., et al. (2013). *Python Materials Genomics (pymatgen): A robust, open-source python library for materials analysis.* Computational Materials Science, 68, 314-319. https://doi.org/10.1016/j.commatsci.2012.10.028
2. Sun, W., et al. (2016). *The thermodynamic scale of inorganic crystalline metastability.* Science Advances, 2, e1600225. https://doi.org/10.1126/sciadv.1600225
3. Bartel, C. J., et al. (2020). *A critical examination of compound stability predictions from machine-learned formation energies.* npj Computational Materials, 6, 97. https://doi.org/10.1038/s41524-020-00362-y
4. Riebesell, J., et al. (2025). *A framework to evaluate machine learning crystal stability predictions.* Nature Machine Intelligence, 7, 836-847. https://doi.org/10.1038/s42256-025-01055-1
5. Wang, A., et al. (2021). *A framework for quantifying uncertainty in DFT energy corrections.* Scientific Reports, 11, 15496. https://doi.org/10.1038/s41598-021-94550-5
6. Cheetham, A. K., & Seshadri, R. (2024). *Artificial Intelligence Driving Materials Discovery? Perspective on the Article: Scaling Deep Learning for Materials Discovery.* Chemistry of Materials, 36, 3490-3495. https://doi.org/10.1021/acs.chemmater.4c00643
7. Leeman, J., et al. (2024). *Challenges in High-Throughput Inorganic Materials Prediction and Autonomous Synthesis.* PRX Energy, 3, 011002. https://doi.org/10.1103/PRXEnergy.3.011002
8. Togo, A., & Tanaka, I. (2015). *First principles phonon calculations in materials science.* Scripta Materialia, 108, 1-5. https://doi.org/10.1016/j.scriptamat.2015.07.021
9. Zeni, C., et al. (2025). *A generative model for inorganic materials design.* Nature, 639, 624-632. https://doi.org/10.1038/s41586-025-08628-5
