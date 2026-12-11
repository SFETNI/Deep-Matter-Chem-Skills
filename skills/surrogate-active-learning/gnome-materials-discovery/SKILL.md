---
name: gnome-materials-discovery
domain: surrogate-active-learning
maturity: draft
tools:
  - GNoME (google-deepmind/materials_discovery)
  - JAX
  - pymatgen
  - VASP
  - numpy
  - pandas
tested_versions:
  # Documented only: the materials_discovery repository's requirements.txt pins
  # jax/jaxlib 0.4.20, flax 0.7.5, jraph 0.0.6.dev0, e3nn-jax 0.20.3, pymatgen 2024.2.20.
  # No GNoME code or data was executed or downloaded in this repository.
  GNoME: "unknown"
  # Execution-verified: ensemble screening, hit-rate and leakage-split code
  # (Workflows 3, 5, 6) ran with these versions (Python 3.14).
  numpy: "2.5.2"
  pandas: "3.0.5"
requires_gpu: true
estimated_runtime: days-to-weeks
---

# GNoME-Inspired Materials Discovery

## Description

This skill covers the scientific workflow behind GNoME-style discovery of inorganic crystals:

- crystal-graph energy models with ensembles and test-time augmentation;
- structure-based candidate generation (symmetry-aware partial substitutions) and composition-based exploration with random structure search;
- uncertainty-filtered screening;
- DFT verification with Materials-Project-compatible settings;
- formation energies, competing phases, and energy above an updating convex hull;
- iterative retraining and dataset versioning;
- leakage and structural-similarity bias, and chemical-space generalization;
- hit-rate and novelty metrics, and reproducible discovery rounds.

It also states exactly what the public GNoME release does and does not let you reproduce, and separates predicted stability, DFT-computed stability, and experimental realization. Invoke it when designing a large-scale screening loop or when using GNoME data or claims.

## Domain Context

**Source.** GNoME (Merchant et al., *Nature* 624, 80–85, 2023) scaled graph neural networks and active learning to propose and DFT-verify inorganic crystals. The paper describes:

- **Two candidate streams:**
  - *Structural:* symmetry-aware partial substitutions (SAPS) on known crystals, which yield more than 10⁹ candidates over the campaign.
  - *Compositional:* oxidation-state-relaxed composition generation, then 100 *ab initio* random structure search (AIRSS) structures per promising composition.
- **GNN energy models:** message passing on crystal graphs with a 4 Å edge cutoff for structural models. Ensembles of 10 give the median prediction and interquartile range. Test-time augmentation scales the lattice over 80–120%. A 50 meV/atom filter decides which candidates go to DFT.
- **DFT:** VASP PBE(+U) with MP-compatible settings and corrections; ferromagnetic initialization only; r²SCAN used for validation.
- **Active learning:** six rounds, with verified structures fed back as training data and as new substitution seeds.

**Reported outcomes (as stated in the paper):**

- 2.2 million structures stable relative to prior work;
- 381,000 new entries on the *updated* hull, which accounts for competition among GNoME's own discoveries;
- precision of stable predictions above 80% for the structural stream and about 33% per 100 trials for the compositional stream, by the final round;
- 736 structures independently realized experimentally. This was identified by matching against ICSD, is a lower bound, and is not synthesis performed by the authors.

**Evidence levels must stay separate:**

1. **Predicted stable:** GNN below a threshold. This is a hypothesis.
2. **DFT-computed stable:** PBE(+U), ferromagnetic, 0 K, ordered, relative to a specific hull snapshot.
3. **Experimentally realized:** synthesized and characterized.

GNoME's headline counts are level 2. Level 3 is a small, retrospectively matched subset. The companion A-Lab paper (Szymanski et al. 2023) reported autonomous synthesis of predicted targets. A re-analysis (Leeman et al. 2024) argued that many products were known or compositionally disordered phases, and a 2026 Author Correction restated "novel" as new to the prediction platform and revised the reported successes.

**Published critique.** Cheetham & Seshadri (2024) argued that many GNoME entries are proposed compounds rather than "materials": not shown to be credible, novel, and useful. Their specific concerns:

- ordered low-symmetry arrangements of chemically similar cations, an artifact of 0 K DFT without configurational entropy;
- many entries containing radioactive elements such as Pm, Ac, and Pa;
- a space-group distribution unlike ICSD;
- sampled entries that matched known structures.

**What the public repository provides** (google-deepmind/materials_discovery):

- **Provided:**
  - JAX model *definitions* (GNoME GNN, NequIP) with basic configs; `load_model` reads a local config and checkpoint;
  - analysis notebooks;
  - data on a public cloud bucket: a stable-materials summary table with MP2020-corrected energies, formation and decomposition energies against several hulls, and a training-membership flag; an r²SCAN table; CIF archives; and MP/OQMD/WBM reference summaries.
- **Licences:** code Apache 2.0; data CC BY-NC 4.0 (non-commercial).
- **Not released, per the README and repository tree:** training pipelines and configs ("upcoming"), SAPS/AIRSS candidate generation, active-learning orchestration, and DFT workflows.
- **Consequence:** the complete GNoME discovery infrastructure **cannot** be reproduced from the public code. A GNoME-*inspired* loop must be assembled from other tools. [EXPERT REVIEW NEEDED: re-check the repository for newly released weights or training code before relying on this statement]

## When to Use This Skill

- Use when designing a large-scale, iterative GNN-plus-DFT screening campaign over substitutions and random structure search.
- Use when using the released GNoME dataset as candidates, reference entries, or training data, with licence and leakage awareness.
- Use when evaluating hit rates, novelty, and generalization claims from a discovery campaign.
- Use when deciding how to version datasets and retrain models across discovery rounds.

## When Not to Use This Skill

- **When a small, targeted chemistry needs a few structures.** Direct DFT on substitutions, or a generative model with validation, is simpler.
- **For claims of experimental discovery from computational stability.** Synthesis evidence is required.
- **For disordered, defective, or finite-temperature-stabilized phases**, unless the workflow explicitly models disorder and entropy.
- **For commercial use of GNoME data without checking CC BY-NC terms.**
- **When reproducing GNoME end to end from the public repository.** The necessary pipelines are not released.

## Core Concepts

- **SAPS:** Symmetry-aware partial substitution: replacing one, some, or all atoms in a Wyckoff-equivalent set of a known structure with substitute elements chosen by data-mined substitution likelihoods. It generates many closely related candidates, which is a source of similarity bias.
- **Composition stream with AIRSS:** Propose compositions, then generate random initial structures and relax them. This tests structure prediction without a template.
- **Ensemble median and IQR:** Prediction and spread across independently trained models. The IQR is a ranking aid, not a calibrated error bar.
- **Test-time lattice augmentation:** Evaluating each candidate at several isotropic lattice scalings and keeping the minimum, which partly compensates for unrelaxed candidate volumes.
- **Updating convex hull:** The hull recomputed after each round including newly verified phases. Candidates can be displaced by their own siblings.
- **Precision of stable predictions ("hit rate"):** The fraction of candidates sent to DFT that are DFT-stable. It depends on the threshold, the stream, the round, and whether failed DFT runs are counted.
- **Similarity bias and leakage:** Substitution-derived test structures resemble training structures. Random splits overstate generalization; hold out chemical systems, prototypes, or element counts according to the claim.
- **Out-of-distribution claim:** The paper reports models trained on up to four-element structures predicting five-plus-element structures. Reproduce such claims with explicit held-out groups.
- **Dataset version:** An immutable, hashed snapshot of the training set, reference hull, and candidate pool at each round.

## Key Workflows

### Workflow 1: Define the search space and reference hull

**Inputs:** allowed elements, maximum atoms per cell, seed-structure sources (MP, OQMD, ICSD-derived, GNoME data subject to licence), and a reference hull snapshot.
**Output:** a frozen round-0 specification.

```yaml
campaign: gnome_inspired_round0
search_space:
  elements: [Li, Na, Mg, Ca, Ti, V, Mn, Fe, Co, Ni, O, S, F, P]
  max_atoms_per_cell: 40
  exclude_radioactive: true            # cf. Cheetham & Seshadri critique
seeds:
  structural: mp_snapshot_2026-09      # record database and date
  substitution_probabilities: hautier_2011_style   # data-mined ionic substitution model
reference_hull:
  sources: [mp_snapshot_2026-09]
  energy_model: "VASP PBE(+U), MP input set, MP2020 corrections"
dft:
  input_set: MPRelaxSet-compatible
  magnetic_initialization: [ferromagnetic, plus antiferromagnetic orderings for top candidates]
screening:
  threshold_meV_atom: 50
  ensemble_size: 10
```

### Workflow 2: Generate candidates (structure-based and composition-based)

**Structural stream (illustrative):** enumerate Wyckoff-equivalent site groups and substitute partially or fully.

```python
# NOT EXECUTED HERE (pymatgen not installed). Simplified SAPS-like enumeration.
import itertools
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def partial_substitutions(structure, old, new, max_fraction=1.0):
    """Yield structures where a subset of one Wyckoff-equivalent set of `old` sites
    is replaced by `new`. Real SAPS also weighs substitutions by data-mined
    probabilities and deduplicates by symmetry; this sketch does neither."""
    sym = SpacegroupAnalyzer(structure, symprec=0.1).get_symmetrized_structure()
    for group in sym.equivalent_indices:
        if str(structure[group[0]].specie) != old:
            continue
        n_max = max(1, int(len(group) * max_fraction))
        for k in range(1, n_max + 1):
            for subset in itertools.combinations(group, k):
                s = structure.copy()
                for i in subset:
                    s.replace(i, new)
                yield s
```

- Deduplicate by symmetry (StructureMatcher) immediately. Partial substitution produces combinatorially many equivalent configurations.
- Check charge balance where it applies, and exclude radioactive or otherwise unusable elements if the target is a usable material.

**Composition stream:** propose compositions (relaxed oxidation-state rules), screen them with a composition model, then generate random structures (AIRSS or another random-structure generator) for promising compositions, relaxing with an ML potential first.

**Diagnostic:** the paper notes that many random-search relaxations fail to converge. Track the convergence fraction per composition and treat persistent failure as informative.

### Workflow 3: Ensemble screening with augmentation

```python
# Execution-verified (numpy 2.5.2, pandas 3.0.5) with mock model functions.
import numpy as np
import pandas as pd


def ensemble_screen(pred_fns, candidates, scale_factors=np.linspace(0.8, 1.2, 20)):
    """pred_fn(candidate, lattice_scale) -> predicted E_hull (eV/atom).
    Per model: minimum over isotropic lattice scalings (test-time augmentation).
    Across models: median and interquartile range."""
    rows = []
    for c in candidates:
        grid = np.array([[f(c, k) for k in scale_factors] for f in pred_fns])
        best = grid.min(axis=1)
        q1, med, q3 = np.percentile(best, [25, 50, 75])
        rows.append({"id": c["id"], "e_hull_pred_median": med, "e_hull_pred_iqr": q3 - q1})
    return pd.DataFrame(rows)


def screen_filter(df, threshold=0.050, iqr_max=None):
    keep = df["e_hull_pred_median"] <= threshold
    if iqr_max is not None:
        keep &= df["e_hull_pred_iqr"] <= iqr_max
    return df[keep].copy()
```

- The GNN predicts energies of *unrelaxed* or ML-relaxed candidates. Convert them to E_hull against the same reference hull used for DFT.
- Large IQR marks candidates the ensemble disagrees on. Reserve part of the DFT budget for them, because they are the most informative for retraining (exploration).
- Calibrate the threshold on the previous round's DFT outcomes rather than fixing 50 meV/atom for all chemistries.

### Workflow 4: DFT verification and hull update

1. Relax the filtered candidates with DFT using the round's fixed input set. Record failures, magnetic orderings attempted, and final forces.
2. Apply the correction scheme used by the reference hull (e.g. MP2020).
3. Recompute the hull including *all* newly verified entries, then recompute E_hull for every candidate. Report both "stable relative to prior reference" and "stable on the updated hull".
4. For candidates intended for downstream use, add r²SCAN or hybrid-functional spot checks, phonons, and alternative magnetic orderings. The paper reports that some PBE-stable entries change under r²SCAN.

Use [crystal-candidate-validation](../../generative-matter/crystal-candidate-validation/SKILL.md) for the stability, dynamical-stability, ordering, and novelty checks.

### Workflow 5: Retraining, dataset versioning, and hit-rate tracking

```python
# Execution-verified (numpy 2.5.2, pandas 3.0.5).
import hashlib
import json
import pandas as pd


def dataset_manifest(df: pd.DataFrame, round_id: int, path: str) -> dict:
    """Freeze a training snapshot: row count, content hash, and per-source counts."""
    payload = df.sort_values(list(df.columns)).to_csv(index=False).encode()
    manifest = {
        "round": round_id,
        "n_rows": int(len(df)),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "sources": df["source"].value_counts().to_dict() if "source" in df else {},
    }
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def hit_rates(dft_results: pd.DataFrame, stable_tol=0.0) -> pd.DataFrame:
    """dft_results: columns round, stream, status ('converged'/'failed'), e_hull_dft."""
    out = []
    for (r, s), g in dft_results.groupby(["round", "stream"]):
        conv = g[g["status"] == "converged"]
        n_stable = int((conv["e_hull_dft"] <= stable_tol).sum())
        out.append({"round": r, "stream": s, "n_submitted": len(g), "n_converged": len(conv),
                    "hit_rate_converged": n_stable / max(len(conv), 1),
                    "hit_rate_submitted": n_stable / max(len(g), 1)})
    return pd.DataFrame(out)
```

- Retrain on the union of verified data, including unstable and failed outcomes as appropriate. Unstable structures teach the model where the hull is not.
- Keep the round's candidate pool, model weights, thresholds, and reference hull hash together.
- Report hit rate both per converged and per submitted calculation, per stream and per round. The definitions change the numbers substantially.

### Workflow 6: Leakage-aware generalization tests

```python
# Execution-verified (numpy 2.5.2, pandas 3.0.5): a random split leaves 52 shared chemical
# systems and 15 shared prototypes; a chemical-system holdout leaves 0 shared systems but
# still 15 shared prototypes; a prototype holdout leaves 0 shared prototypes.
import re
import numpy as np


def chemsys(formula: str) -> str:
    return "-".join(sorted(set(re.findall(r"[A-Z][a-z]?", formula))))


def group_holdout(df, group_col, test_frac=0.2, seed=0):
    groups = np.array(sorted(map(str, df[group_col].unique())), dtype=object)
    groups = np.random.default_rng(seed).permutation(groups)
    n_test = max(1, int(round(test_frac * len(groups))))
    return df[group_col].astype(str).isin(set(groups[:n_test])).to_numpy()


def leakage_report(df, test_mask, cols=("chemsys", "prototype")):
    tr, te = df[~test_mask], df[test_mask]
    return {c: int(len(set(tr[c]) & set(te[c]))) for c in cols if c in df}
```

Choose the holdout to match the claim:

- **New compositions in known structure types:** chemical-system holdout.
- **New structure types:** prototype holdout.
- **Higher-order chemistry:** an element-count holdout, as in the paper's four-to-five-plus-element test.

Report results for each, and never only a random split.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Predicted stability reported as discovery | Large "discovered" counts without DFT | Level-1 evidence presented as level 2 or 3 | Check evidence tier for each count | Report tiers separately |
| Stale or incompatible hull | Candidates later displaced or mis-ranked | Hull not updated; mixed energy models | Recompute with all verified entries; audit corrections | Update hull every round; one energy model |
| Similarity-inflated accuracy | Excellent test MAE, poor performance on new chemistries | Substitution children in both train and test | Group holdout by chemsys/prototype | Leakage-aware splits matched to the claim |
| Ordered artifacts of disordered phases | Low-symmetry orderings of similar cations predicted stable | 0 K DFT without configurational entropy | Ordering flags; comparison with known disordered phases | Expert review; disorder modelling |
| Implausible chemistry | Many entries with radioactive or unusual elements | Unconstrained search space | Element statistics of predictions | Constrain search space to usable elements |
| Magnetic ground state wrong | Transition-metal compounds mis-ranked | Ferromagnetic initialization only | Enumerate magnetic orderings for top candidates | Add AFM orderings before final ranking |
| Hit rate definitions inconsistent | Hit rates not comparable across rounds | Failed calculations excluded in some rounds | Report per-submitted and per-converged | Fix definition in campaign spec |
| Overreliance on IQR | Confident wrong predictions | IQR uncalibrated, ensembles share biases | Compare IQR with DFT errors | Calibrate; reserve exploration budget |
| Licence violation | Data cannot be used as intended | CC BY-NC terms ignored | Licence audit | Use only within licence; cite data |
| Irreproducible rounds | Cannot regenerate a round's candidate list | Unversioned pools, weights, or hulls | Manifest presence and hashes | Freeze and hash every round's artifacts |

## Best Practices

- Keep predicted, DFT-verified, and experimentally realized results in separate columns and counts.
- Recompute the hull every round including the campaign's own verified phases. Report stability on the updated hull.
- Use leakage-aware holdouts that match the generalization claim, and report several.
- Report hit rates per stream and round, per submitted and per converged calculation.
- Retrain on stable, unstable, and failed outcomes, and version every round's data, weights, thresholds, and hull.
- Constrain the search space to chemically usable elements when the goal is usable materials.
- Add alternative magnetic orderings, r²SCAN spot checks, phonons, and disorder review before experimental prioritization.
- Do not claim to reproduce GNoME from the public repository; describe a GNoME-inspired pipeline and its actual components.

## Integration with Other Skills

- **[crystal-property-gnn](../../geometric-deep-learning/crystal-property-gnn/SKILL.md):** Crystal-graph construction, training, and chemistry-aware splits for the energy models used in screening.
- **[crystal-candidate-validation](../../generative-matter/crystal-candidate-validation/SKILL.md):** Structural, novelty, DFT-stability, and synthesis-plausibility gates for screened candidates.
- **[materials-discovery-closed-loop](../materials-discovery-closed-loop/SKILL.md):** General acquisition, termination, and human-checkpoint framework that a GNoME-style campaign instantiates.
- **[high-throughput-dft](../../electronic-structure/high-throughput-dft/SKILL.md):** DFT relaxation and static workflows with consistent input sets and error handling.
- **[materials-databases-access](../../scientific-data/materials-databases-access/SKILL.md):** Seed structures, reference entries, snapshot provenance, and compatible phase diagrams.
- **[active-learning-mlp](../../ml-interatomic-potentials/active-learning-mlp/SKILL.md):** Related active-learning loop design for interatomic potentials, including committee uncertainty and dataset versioning.
- **[reproducibility-workflow](../../scientific-data/reproducibility-workflow/SKILL.md):** Hashing and versioning of datasets, models, and hull snapshots across rounds.

## Key References

1. Merchant, A., Batzner, S., Schoenholz, S. S., Aykol, M., Cheon, G., & Cubuk, E. D. (2023). *Scaling deep learning for materials discovery.* Nature, 624, 80-85. https://doi.org/10.1038/s41586-023-06735-9
2. Google DeepMind. *materials_discovery: GNoME model definitions and dataset.* GitHub. https://github.com/google-deepmind/materials_discovery
3. Cheetham, A. K., & Seshadri, R. (2024). *Artificial Intelligence Driving Materials Discovery? Perspective on the Article: Scaling Deep Learning for Materials Discovery.* Chemistry of Materials, 36, 3490-3495. https://doi.org/10.1021/acs.chemmater.4c00643
4. Szymanski, N. J., et al. (2023). *An autonomous laboratory for the accelerated synthesis of novel materials.* Nature, 624, 86-91. https://doi.org/10.1038/s41586-023-06734-w. Title as originally published; after the 2026 Author Correction (Nature 650, E1; https://doi.org/10.1038/s41586-025-09992-y) the record reads "...synthesis of inorganic materials".
5. Leeman, J., et al. (2024). *Challenges in High-Throughput Inorganic Materials Prediction and Autonomous Synthesis.* PRX Energy, 3, 011002. https://doi.org/10.1103/PRXEnergy.3.011002
6. Pickard, C. J., & Needs, R. J. (2011). *Ab initio random structure searching.* Journal of Physics: Condensed Matter, 23, 053201. https://doi.org/10.1088/0953-8984/23/5/053201
7. Hautier, G., Fischer, C., Ehrlacher, V., Jain, A., & Ceder, G. (2011). *Data mined ionic substitutions for the discovery of new compounds.* Inorganic Chemistry, 50, 656-663. https://doi.org/10.1021/ic102031h
8. Bartel, C. J., et al. (2020). *A critical examination of compound stability predictions from machine-learned formation energies.* npj Computational Materials, 6, 97. https://doi.org/10.1038/s41524-020-00362-y
