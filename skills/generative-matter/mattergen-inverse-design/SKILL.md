---
name: mattergen-inverse-design
domain: generative-matter
maturity: draft
tools:
  - MatterGen
  - MatterSim
  - pymatgen
  - PyTorch
  - pandas
tested_versions:
  # Documented compatibility only; MatterGen itself was NOT executed in this repository.
  # Source: microsoft/mattergen v1.0.3 (tag 2025-07-23; PyPI 1.0.3), pyproject pins
  # torch==2.2.1 on Linux (cu121), pytorch-lightning==2.0.6, hydra-core==1.3.1,
  # numpy<2.0, mattersim>=1.1, pymatgen>=2024.6.4; Python >=3.10.
  MatterGen: "unknown"
  # Execution-verified: the guidance trade-off analysis (Workflow 5) ran with these.
  pandas: "3.0.5"
  numpy: "2.5.2"
requires_gpu: true
estimated_runtime: hours-to-days
---

# MatterGen Inverse Design

## Description

This skill covers the practical MatterGen workflow for inverse design of inorganic crystals:

- choosing between unconditional and property-conditioned checkpoints;
- chemical-system, space-group, magnetic, electronic, and mechanical conditioning;
- the classifier-free guidance factor;
- adapter fine-tuning on new property labels;
- sampling budgets, configuration, and checkpoint provenance, plus GPU requirements;
- the repository's evaluation pipeline (MatterSim relaxation, ordered/disordered matching, MP2020 or TRI2024 corrections);
- measuring conditional property satisfaction;
- trade-offs among novelty, stability, and target success;
- multiobjective conditioning;
- failure modes rooted in the training distribution.

Invoke this skill when generating candidates with MatterGen for a target property or chemistry. Use [crystal-diffusion](../crystal-diffusion/SKILL.md) for general diffusion-model background.

## Domain Context

**Source.** MatterGen (Zeni et al., *Nature* 639, 624–632, 2025; 26 authors) is a diffusion model that jointly denoises:

- atom types, with categorical diffusion to a masked state;
- fractional coordinates, with wrapped-normal noise;
- the periodic lattice, with diffusion toward a cubic lattice at the training data's mean atomic density.

The score network is equivariant (GemNet-based per the model card, about 46.8M parameters). The base model is pretrained on Alex-MP-20: about 607,683 stable structures with at most 20 atoms, recomputed from Materials Project and Alexandria and all within 0.1 eV/atom of the hull.

**How conditioning works:**

- Property conditioning uses **adapter modules** injected into each layer of the base model, fine-tuned on a labelled dataset.
- Sampling uses **classifier-free guidance** with factor γ (`--diffusion_guidance_factor`). γ = 0 is unconditional. Larger γ follows the condition more closely at the cost of diversity and realism.
- In the released `generate.py`, γ defaults to 0.0 if it is not set. A conditional checkpoint run without γ is effectively unconditional.

**Released checkpoints (repository README):**

- unconditional: `mattergen_base` (Alex-MP-20) and `mp_20_base` (MP-20);
- single-property: `chemical_system`, `space_group`, `dft_mag_density`, `dft_band_gap`, `ml_bulk_modulus`;
- joint: `dft_mag_density_hhi_score` and `chemical_system_energy_above_hull`.

The README notes the checkpoints **were re-trained with the public code and are not identical to those used in the paper**, so paper numbers are not guaranteed reproducible with them.

**What "success" means in the paper:**

- **Stable:** DFT energy after relaxation within 0.1 eV/atom of the convex hull of a reference set (Alex-MP-ICSD, about 850k structures).
- **Unique:** not matching any other generated structure.
- **New:** not matching the reference set extended with disordered ICSD structures, using an ordered–disordered matcher.
- SUN = stable, unique, and new.
- **Repository evaluation differs:** it relaxes and scores with the MatterSim ML potential by default, not DFT, and the README warns that results "may give different results than DFT evaluation". ICSD structures are not distributed for licensing reasons, so the public reference set differs from the paper's.

**Experimental validation:** one compound, TaCr₂O₆, generated for a 200 GPa bulk-modulus target. The synthesized phase was compositionally disordered, unlike the ordered generated structure, and its measured bulk modulus was below target (the paper reports agreement within 20%).

**Model-card limitations:**

- at most 20 atoms per cell;
- no organic or non-crystalline materials;
- noble gases, Tc, Pm, and Z > 84 removed from training;
- performance degrades at extreme property values with sparse labels;
- adapter fine-tuning needs "at least several thousands" of labelled structures;
- the paper notes a bias toward low-symmetry (P1) structures for larger cells.

[EXPERT REVIEW NEEDED: practical lower bound on labelled data and on target extremeness for reliable adapter conditioning in a new property]

## When to Use This Skill

- Use when generating candidate crystals constrained to a chemical system, space group, or target property for which a released checkpoint or sufficient labels exist.
- Use when fine-tuning an adapter on several thousand labelled structures for a new scalar property.
- Use when a design task needs a pool of candidates for downstream DFT screening, with explicit trade-offs between target satisfaction and stability or novelty.
- Use when comparing MatterGen against substitution or random-search baselines under identical evaluation.

## When Not to Use This Skill

- **For cells with more than 20 atoms**, or for disordered, defective, molecular, porous-framework, or amorphous targets outside the training distribution.
- **For elements excluded from training**, or chemistries poorly represented in Alex-MP-20.
- **When the property target lies far outside the labelled range.** Guidance extrapolates poorly at sparse label extremes.
- **When MatterSim-based evaluation is taken as final stability.** DFT verification is required for any stability claim.
- **For a single known composition where structure prediction is the goal.** Ab initio random structure searching or evolutionary methods, or MatterGen's dedicated CSP mode with appropriate validation, may be more appropriate than open-ended generation.

## Core Concepts

- **Base versus fine-tuned checkpoint:** The base model samples the training distribution. Fine-tuned (adapter) checkpoints add property embeddings and require γ > 0 to have any effect.
- **Guidance factor γ:** Classifier-free guidance strength. It trades target adherence against diversity and realism; there is no universally right value, so sweep it.
- **Conditioning variable types:** Categorical (chemical system, space group) or continuous (magnetic density, band gap, bulk modulus, energy above hull, HHI score). Continuous targets are only as good as the labels, whether DFT or ML. `ml_bulk_modulus` was trained on ML-predicted moduli.
- **Sampling budget:** Number of structures generated, set by `--batch_size` × `--num_batches`. All rates should be normalized per generated structure to compare budgets.
- **SUN rate:** The fraction of generated structures that are stable, unique, and new under stated reference data, matcher, relaxation method, and energy correction.
- **Conditional satisfaction:** The fraction of SUN candidates whose *independently computed* property meets the target. The conditioning value itself is not evidence.
- **Ordered–disordered matching:** The repository's default `--structure_matcher='disordered'` counts an ordered candidate as known if it matches a known disordered phase. This is stricter novelty than ordered matching.
- **Energy correction scheme:** `MP2020` (default) or `TRI2024`. The README recommends TRI2024 for anything beyond benchmarking. State which was used.

## Key Workflows

### Workflow 1: Define the design target and choose the checkpoint

**Inputs:** target property and value, allowed elements or chemical systems, symmetry constraints, cell-size limit, label source.
**Output:** a generation plan with checkpoint, γ grid, budget, and evaluation definition, written *before* sampling.

```yaml
design_target:
  property: dft_mag_density          # must match a released checkpoint or a fine-tuned adapter
  target_value: 0.15                 # units as in the training labels (A^-3 for magnetic density)
  success_criterion: ">= 0.12 by DFT on SUN candidates"
  constraints:
    max_atoms_per_cell: 20           # training limit
    excluded_elements: [He, Ne, Ar, Kr, Xe, Tc, Pm]   # plus Z > 84 per model card
checkpoint:
  pretrained_name: dft_mag_density
  note: "re-trained public checkpoint; not identical to paper checkpoint"
sampling:
  guidance_grid: [0.0, 1.0, 2.0, 4.0]
  batch_size: 16
  num_batches: 64                    # 1,024 structures per guidance value
  seeds: [42]
evaluation:
  relax: mattersim                   # triage only
  structure_matcher: disordered
  energy_correction_scheme: TRI2024
  dft_verification: "top candidates per guidance value"
```

### Workflow 2: Generate (unconditional, single- and multi-property)

Commands as given in the MatterGen README:

```bash
# Unconditional ("Unconditional generation")
export MODEL_NAME=mattergen_base
export RESULTS_PATH=results/
mattergen-generate $RESULTS_PATH --pretrained-name=$MODEL_NAME --batch_size=16 --num_batches 1

# Property-conditioned ("Property-conditioned generation")
export MODEL_NAME=dft_mag_density
export RESULTS_PATH="results/$MODEL_NAME/"
mattergen-generate $RESULTS_PATH --pretrained-name=$MODEL_NAME --batch_size=16 \
  --properties_to_condition_on="{'dft_mag_density': 0.15}" --diffusion_guidance_factor=2.0

# Multiple properties ("Multiple property-conditioned generation")
export MODEL_NAME=chemical_system_energy_above_hull
mattergen-generate $RESULTS_PATH --pretrained-name=$MODEL_NAME --batch_size=16 \
  --properties_to_condition_on="{'energy_above_hull': 0.05, 'chemical_system': 'Li-O'}" \
  --diffusion_guidance_factor=2.0
```

- Outputs are `generated_crystals_cif.zip` and `generated_crystals.extxyz`, plus `generated_trajectories.zip` when trajectories are recorded.
- Use `--seed` for reproducibility, and `--model_path` instead of `--pretrained-name` for your own checkpoints.
- The README spells the flag `--diffusion_guidance_factor` in its commands and `--diffusion-guidance-factor` in one tip. Use the form that the installed CLI's `--help` lists.
- **Guidance sweep:** run one results directory per γ, with identical budgets and seeds, so that differences come only from γ.

### Workflow 3: Post-process and hand off to validation

```python
# NOT EXECUTED HERE (pymatgen/MatterGen not installed in this environment).
import zipfile
from pathlib import Path
from pymatgen.core import Structure


def load_generated(results_dir: str) -> list[tuple[str, Structure]]:
    out = []
    with zipfile.ZipFile(Path(results_dir) / "generated_crystals_cif.zip") as z:
        for name in sorted(z.namelist()):
            if name.endswith(".cif"):
                out.append((name, Structure.from_str(z.read(name).decode(), fmt="cif")))
    return out
```

Then run [crystal-candidate-validation](../crystal-candidate-validation/SKILL.md) stages 0–6:

- geometry, composition, and atom-count checks;
- symmetry profile;
- deduplication;
- novelty against MP or Alexandria *and* Alex-MP-20, the training set;
- MatterSim pre-relaxation and ordering flags.

Check that the requested chemical system or space group was actually produced, and report the fraction that complies.

### Workflow 4: Repository evaluation, then DFT verification

```bash
# README "Evaluation" (MatterSim relaxation; triage, not final stability)
mattergen-evaluate --structures_path=$RESULTS_PATH --relax=True --structure_matcher='disordered' \
  --save_as="$RESULTS_PATH/metrics.json"
# Optional README flags: --energy_correction_scheme="TRI2024"
#   --potential_load_path="MatterSim-v1.0.0-5M.pth" --save_detailed_as='detailed_metrics.json'
#   --structures_output_path="relaxed_structures.extxyz"
```

- The detailed output includes per-structure `energy_above_hull`, `self_consistent_energy_above_hull`, stability, novelty, and uniqueness. Keep the whole file with the run provenance.
- The default reference dataset (downloaded on first use) is not the paper's Alex-MP-ICSD. Custom references can be built with `ReferenceDataset.from_entries`, per the README. Novelty and hull results depend on that choice.
- **DFT step:** relax and evaluate the top candidates per γ with settings compatible with the reference hull, as in crystal-candidate-validation stage 7. Then compute the *target property* independently, by DFT or a validated model.

### Workflow 5: Measure conditional property satisfaction and trade-offs

**Inputs:** per-structure flags (valid, unique, novel, stable) and independently computed property values, for each γ.
**Output:** a trade-off table normalized per generated structure.

```python
# Execution-verified (pandas 3.0.5) on synthetic data. Unevaluated properties count as
# misses (conservative).
import numpy as np
import pandas as pd


def guidance_tradeoff(df, target, tol, direction="ge"):
    out = []
    for g, d in df.groupby("guidance"):
        sun = d["is_valid"] & d["is_unique"] & d["is_novel"] & d["is_stable"]
        p = d["prop"]
        hit = {"ge": p >= target - tol, "le": p <= target + tol}.get(direction, (p - target).abs() <= tol)
        hit = hit & p.notna()
        out.append({
            "guidance": g, "n_generated": len(d),
            "sun_rate": float(sun.mean()),
            "property_evaluated_frac": float(p.notna().mean()),
            "hit_rate_among_sun": float((hit & sun).sum() / max(sun.sum(), 1)),
            "sun_and_hit_per_generated": float((hit & sun).mean()),
            "prop_median_sun": float(p[sun].median()) if sun.any() else np.nan,
        })
    return pd.DataFrame(out).sort_values("guidance")
```

Interpretation:

- The decision metric is usually `sun_and_hit_per_generated`, or per DFT calculation spent: how many usable candidates per unit budget.
- Stronger guidance typically raises target adherence while lowering diversity and stability. Find the γ that maximizes useful yield for *this* target rather than copying the README value.
- **Compare against baselines.** The paper's bulk-modulus study compared generation with screening a known database under a fixed DFT budget, and showed a gain at extreme targets. Run the same baseline for your target.

### Workflow 6: Fine-tune an adapter on a new property

```bash
# README "Fine-tuning on property data"
export PROPERTY=dft_mag_density
mattergen-finetune adapter.pretrained_name=mattergen_base data_module=mp_20 \
  +lightning_module/diffusion_module/model/property_embeddings@adapter.adapter.property_embeddings_adapt.$PROPERTY=$PROPERTY \
  ~trainer.logger data_module.properties=["$PROPERTY"]
```

**Data:**

- Convert custom CSVs with `csv-to-dataset --csv-folder ... --dataset-name ... --cache-folder ...`.
- Keep labels on one level of theory. Hold out labelled structures to test whether conditioning moves the property distribution as intended.

**Checks:**

- Generate at several γ values.
- Compute the property independently, not with the same ML predictor used for labels if it can be avoided.
- Confirm a monotone shift of the property distribution with target value. Absence of a shift means the adapter has not learned usable conditioning.

**Multiple properties:** repeat the property-embedding override for each property and list all of them in `data_module.properties`.

### Workflow 7: Multiobjective design

- Use joint checkpoints (e.g. `dft_mag_density_hhi_score`, `chemical_system_energy_above_hull`) or fine-tune multi-property adapters.
- Joint conditioning narrows the effective training support. Check how many training structures lie near the requested *combination*, not only near each target separately.
- After verification, rank SUN candidates on a Pareto front of the verified objectives (e.g. E_hull, property, supply-risk score). Use [materials-discovery-closed-loop](../../surrogate-active-learning/materials-discovery-closed-loop/SKILL.md) for acquisition across rounds.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Conditioning silently off | Conditional and unconditional outputs look alike | `--diffusion_guidance_factor` omitted (default 0.0) | Compare property distributions at γ = 0 vs γ > 0 | Set γ explicitly; sweep it |
| Target adherence without stability | High hit rate, low SUN rate at large γ | Guidance pushes samples off the data manifold | Trade-off table across γ | Choose γ by useful yield per budget |
| Out-of-support target | Property shift saturates; many invalid structures | Target beyond sparse label extremes | Label histogram vs target | Moderate target; more labels; accept lower ambition |
| Training-set regurgitation | "Novel" structures are Alex-MP-20 entries | Novelty checked only against an external database | Match against training corpus | Add training data to the novelty reference |
| ML evaluation taken as stability | Candidates "stable" by MatterSim fail in DFT | Default pipeline relaxes with an MLFF | DFT on a sample of MatterSim-stable candidates | Report MatterSim results as triage; verify with DFT |
| Reference-set mismatch | SUN rates differ from paper | Public reference lacks ICSD; re-trained checkpoints | Record reference dataset and checkpoint | Compare only within identical evaluation settings |
| Ordered artifact of a disordered phase | Synthesized phase is disordered | 0 K ordered generation | Ordering flags; disordered matcher | Treat ordered prediction as hypothesis; consider disorder |
| Low-symmetry bias | Most samples P1, especially larger cells | Known model behaviour | Space-group histogram vs training | Space-group conditioning; symmetry tolerance sweep after relaxation |
| Unsupported cell or chemistry | Garbage or invalid outputs | >20 atoms or excluded elements requested | Check request against model card | Stay within supported domain |
| Irreproducible runs | Results cannot be regenerated | Seed, checkpoint, γ, or version not recorded | Provenance audit | Record all of them per results directory |

## Best Practices

- Write the target, success criterion, γ grid, budget, and evaluation settings before sampling.
- Always set and record `--diffusion_guidance_factor`; sweep it per target.
- Normalize all rates per generated structure, and report useful yield per DFT calculation.
- Check novelty against the training corpus and disordered experimental entries.
- Treat MatterSim-based evaluation as triage. Verify stability and the target property independently with DFT.
- Record checkpoint name, package version, seed, reference dataset, matcher, and correction scheme with every run.
- Report that public checkpoints are re-trained versions when comparing with paper numbers.
- Benchmark against database screening or substitution baselines for the same target and budget.

## Integration with Other Skills

- **[crystal-diffusion](../crystal-diffusion/SKILL.md):** General background on crystal diffusion models (DiffCSP, CDVAE, flow matching). This skill provides the MatterGen-specific, CLI-level workflow.
- **[crystal-candidate-validation](../crystal-candidate-validation/SKILL.md):** Downstream validation, deduplication, novelty, DFT stability, and decision workflow for generated candidates.
- **[mattersim-workflow](../../ml-interatomic-potentials/mattersim-workflow/SKILL.md):** MatterSim relaxation and energy conventions used by MatterGen's evaluation pipeline.
- **[materials-discovery-closed-loop](../../surrogate-active-learning/materials-discovery-closed-loop/SKILL.md):** Iterative acquisition, retraining, and resource allocation across generation rounds.
- **[high-throughput-dft](../../electronic-structure/high-throughput-dft/SKILL.md):** DFT verification of shortlisted candidates.
- **[materials-databases-access](../../scientific-data/materials-databases-access/SKILL.md):** Reference entries for novelty and hull construction with snapshot provenance.
- **[reproducibility-workflow](../../scientific-data/reproducibility-workflow/SKILL.md):** Versioning of checkpoints, sampling configurations, outputs, and evaluation files.

## Key References

1. Zeni, C., et al. (2025). *A generative model for inorganic materials design.* Nature, 639, 624-632. https://doi.org/10.1038/s41586-025-08628-5
2. Microsoft Research AI for Science. *MatterGen source code, model card, and checkpoints* (v1.0.3). GitHub. https://github.com/microsoft/mattergen
3. Yang, H., et al. (2024). *MatterSim: A Deep Learning Atomistic Model Across Elements, Temperatures and Pressures.* arXiv:2405.04967 (preprint). https://doi.org/10.48550/arXiv.2405.04967
4. Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance.* arXiv:2207.12598. https://arxiv.org/abs/2207.12598
5. Houlsby, N., et al. (2019). *Parameter-Efficient Transfer Learning for NLP.* Proceedings of the 36th International Conference on Machine Learning (ICML 2019). https://arxiv.org/abs/1902.00751
6. Cheetham, A. K., & Seshadri, R. (2024). *Artificial Intelligence Driving Materials Discovery? Perspective on the Article: Scaling Deep Learning for Materials Discovery.* Chemistry of Materials, 36, 3490-3495. https://doi.org/10.1021/acs.chemmater.4c00643
