---
name: materials-discovery-closed-loop
domain: surrogate-active-learning
maturity: draft
tools:
  - numpy
  - pandas
  - scipy
  - pymatgen
  - MatterGen
  - MatterSim
tested_versions:
  # Execution-verified: ledger, acquisition, Pareto, hypervolume, diverse-batch and
  # termination code (Workflows 2-6) ran with these versions (Python 3.14).
  numpy: "2.5.2"
  pandas: "3.0.5"
  scipy: "1.18.0"
  # Generator, MLIP and DFT steps are orchestrated, not executed, by this skill.
  pymatgen: "unknown"
requires_gpu: false
estimated_runtime: days-to-weeks
---

# Closed-Loop Materials Discovery

## Description

This skill is a research workflow that integrates candidate generation, structure validation, surrogate screening, DFT verification, model updating, and next-candidate selection into an auditable closed loop for inorganic materials discovery. It covers:

- defining the target property and the feasible design space;
- choosing between generative and substitution/search-based candidates;
- ML-potential or GNN prescreening, novelty filtering, and stability and property prediction;
- uncertainty-aware acquisition, exploration versus exploitation, multiobjective (Pareto/hypervolume) selection, and diverse batches;
- DFT allocation and retraining, with failed calculations kept as data;
- leakage control, provenance and training-set versioning;
- experimental prioritization, termination criteria, resource allocation, and human decision checkpoints.

It enforces a strict separation of predicted, DFT-verified, and experimentally validated outcomes. Invoke it when planning or running a multi-round discovery campaign.

## Domain Context

A discovery loop repeats:

**generate → validate → screen → verify (DFT) → update models → select next**

Each arrow is a place where errors compound silently:

- a generator can reproduce its training set;
- a screen can be biased toward chemistries it already knows;
- DFT can be run with incompatible settings or a stale hull;
- retraining on substitution-derived data can inflate apparent accuracy;
- acquisition can over-exploit a narrow region.

Large published campaigns illustrate both the power and the pitfalls. GNoME (Merchant et al. 2023) ran six rounds of GNN-filtered DFT, and its hit rates rose with each round. MatterGen (Zeni et al. 2025) showed property-conditioned generation can beat database screening at extreme targets for a fixed DFT budget. Critiques of the GNoME and A-Lab claims (Cheetham & Seshadri 2024; Leeman et al. 2024; the 2026 A-Lab Author Correction) show how computational stability, novelty, and synthesis claims can be overstated when evidence levels are conflated.

**Evidence tiers** (never pooled in a count or a headline):

1. **Predicted:** generator or surrogate output. A hypothesis.
2. **DFT-verified:** relaxed and evaluated at a stated level of theory against a compatible, current hull. Stable or metastable within a stated window.
3. **Experimentally validated:** synthesized, phase-identified (with disorder considered), and the property measured.

**Active-learning logic** (Lookman et al. 2019):

- Exploitation picks candidates predicted best.
- Exploration picks candidates whose outcome is most uncertain or most informative for the model.
- Batch selection must also enforce diversity, because surrogate errors are correlated within chemical families.
- Uncertainty estimates from ensembles or ML potentials must be calibrated on the campaign's own DFT outcomes before acquisition relies on them. [EXPERT REVIEW NEEDED: calibration method and minimum DFT sample per chemical family before uncertainty-driven acquisition is trustworthy]

## When to Use This Skill

- Use when planning a multi-round campaign that combines generative models or substitution/search with ML screening and DFT verification.
- Use when allocating a fixed DFT (or experimental) budget across candidates with uncertain predictions and multiple objectives.
- Use when retraining surrogates on campaign data and needing leakage-safe evaluation and versioning.
- Use when deciding when to stop a campaign, and what evidence supports a "discovery" claim.
- Use when preparing an experimental shortlist with explicit human checkpoints.

## When Not to Use This Skill

- **For a single-shot screen with no retraining or iteration.** Use crystal-candidate-validation directly.
- **When the target property cannot be computed or reliably proxied.** The loop then optimizes a proxy that may not transfer.
- **When the design space is small enough to compute exhaustively with DFT.**
- **For autonomous experimental execution without human oversight.** This skill keeps humans at the decision points by design.
- **When generator, surrogate, and DFT settings cannot be held consistent across rounds.** Round-to-round comparisons are then meaningless.

## Core Concepts

- **Design space:** Allowed elements, stoichiometries, cell sizes, structure types, and processing constraints. Defining it is the most consequential decision.
- **Objective and constraints:** For example, maximize bulk modulus subject to E_hull ≤ 50 meV/atom, no critical-supply elements, and band gap > 1 eV. Constraints should be explicit and verifiable.
- **Candidate sources:** Generative (MatterGen, diffusion models), structural substitution (GNoME-style SAPS), random/evolutionary search (AIRSS, USPEX), database screening. Keep a baseline source.
- **Surrogate stack:** ML potential for relaxation and energy (e.g. MatterSim), GNN for E_hull or properties, each with calibrated uncertainty.
- **Acquisition:** Probability of feasibility (e.g. P(E_hull ≤ τ)), lower or upper confidence bounds, expected improvement or hypervolume improvement for multiple objectives.
- **Pareto front and hypervolume:** The set of non-dominated verified candidates, and the dominated volume relative to a reference point. Hypervolume growth tracks progress on several objectives at once.
- **Diverse batch:** A batch built under a minimum distance in composition or structure space, so one surrogate error does not waste the whole batch.
- **Campaign ledger:** An append-only event log of each candidate's tier transitions (generated → valid → screened → DFT outcome → experiment). It is the single source of truth for counts.
- **Failed calculation:** A DFT run that does not converge, or a relaxation that changes structure type. It is informative data about the candidate and the pipeline, not noise to drop.
- **Human checkpoint:** A scheduled review where a person approves the design space, DFT allocations, retraining, and experimental shortlists.

## Key Workflows

### Workflow 1: Campaign specification and design space

Write and freeze this before round 0:

```yaml
campaign: high_modulus_oxides_2026
objective:
  maximize: bulk_modulus_GPa          # verified by DFT elastic constants
  constraints:
    e_hull_eV_atom_max: 0.05          # on the current compatible hull
    band_gap_eV_min: 1.0
    excluded_elements: [Tc, Pm, Ac, Pa, Hg, Cd]
design_space:
  chemical_systems: "ternary and quaternary oxides of Mg, Al, Si, Ti, Zr, Hf, Ta, Nb"
  max_atoms_per_cell: 20
candidate_sources:
  - {name: mattergen_ml_bulk_modulus, share: 0.5}
  - {name: substitution_from_mp, share: 0.3}
  - {name: database_screen_baseline, share: 0.2}   # keep a baseline in every round
surrogates:
  relaxation: mattersim-v1.0.0-5M
  e_hull: "GNN ensemble, calibrated per round on DFT"
budget:
  dft_relaxations_per_round: 200
  elastic_calculations_per_round: 40
  rounds_max: 6
human_checkpoints: [design_space_approval, per_round_dft_allocation, retraining_approval,
                    experimental_shortlist]
evidence_tiers: [predicted, dft_verified, experimentally_validated]
```

### Workflow 2: Campaign ledger with evidence tiers

```python
# Execution-verified (pandas 3.0.5, numpy 2.5.2). DFT history is kept, so later
# experimental events do not erase DFT outcomes in round summaries.
import numpy as np
import pandas as pd

TIERS = ("generated", "valid_structure", "ml_screened", "dft_submitted", "dft_failed",
         "dft_stable", "dft_metastable", "dft_unstable",
         "experiment_attempted", "experiment_failed", "experiment_confirmed")


class CampaignLedger:
    def __init__(self):
        self.events = []

    def record(self, candidate_id, round_, tier, **fields):
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier}")
        self.events.append({"candidate_id": candidate_id, "round": round_, "tier": tier, **fields})

    def frame(self):
        return pd.DataFrame(self.events)

    def round_summary(self):
        df = self.frame()
        dft_t = ("dft_stable", "dft_metastable", "dft_unstable", "dft_failed")
        dft = df[df["tier"].isin(dft_t)].groupby("candidate_id", sort=False).tail(1)
        tab = pd.crosstab(dft["round"], dft["tier"]).reindex(columns=list(dft_t), fill_value=0)
        done = tab["dft_stable"] + tab["dft_metastable"] + tab["dft_unstable"]
        tab["hit_rate_converged"] = tab["dft_stable"] / done.replace(0, np.nan)
        tab["hit_rate_submitted"] = tab["dft_stable"] / (done + tab["dft_failed"]).replace(0, np.nan)
        exp = df[df["tier"].str.startswith("experiment")].groupby("candidate_id").tail(1)
        tab.attrs["experimental"] = exp["tier"].value_counts().to_dict()
        return tab
```

Every reported number (candidates generated, screened, DFT-stable, synthesized) must be derivable from the ledger. Keep failure reasons as fields, e.g. `fail_reason="SCF not converged"` or `"relaxed to known prototype"`.

### Workflow 3: Generate, validate, and screen

1. **Generate** from each source at its budget share. Record source, checkpoint or seed, and settings. See [mattergen-inverse-design](../../generative-matter/mattergen-inverse-design/SKILL.md) and [gnome-materials-discovery](../gnome-materials-discovery/SKILL.md).
2. **Validate** with [crystal-candidate-validation](../../generative-matter/crystal-candidate-validation/SKILL.md) stages 0–4: geometry, symmetry, deduplication against *all* previous rounds, and novelty against databases and training corpora.
3. **Prescreen:** relax with an ML potential ([mattersim-workflow](../../ml-interatomic-potentials/mattersim-workflow/SKILL.md)), then predict E_hull and target properties with uncertainty.
4. **Feasibility probability:** compute P(feasible) using uncertainties calibrated on previous rounds' DFT outcomes.

```python
# Execution-verified (scipy 1.18.0).
import numpy as np
from scipy.stats import norm


def prob_below(mean, std, threshold):
    return norm.cdf((threshold - np.asarray(mean)) / np.maximum(np.asarray(std), 1e-12))


def lcb(mean, std, kappa=1.0):
    """Lower confidence bound for a quantity to minimize; kappa sets exploration."""
    return np.asarray(mean) - kappa * np.asarray(std)
```

### Workflow 4: Multiobjective acquisition and diverse batch selection

```python
# Execution-verified (numpy 2.5.2): Pareto mask matches brute force; 2D hypervolume of
# {(1,3),(2,2),(3,1)} with reference (4,4) = 6.0; diverse batches respect the minimum distance.
import numpy as np


def pareto_mask(Y, minimize):
    Y = np.asarray(Y, float) * np.where(minimize, 1.0, -1.0)
    mask = np.ones(len(Y), bool)
    for i in range(len(Y)):
        if mask[i] and (np.all(Y <= Y[i], axis=1) & np.any(Y < Y[i], axis=1)).any():
            mask[i] = False
    return mask


def hypervolume_2d(Y, ref):
    """Both objectives minimized (negate maximized ones); ref worse than all points."""
    Y = np.asarray(Y, float)
    Y = Y[np.all(Y < ref, axis=1)]
    Y = Y[np.argsort(Y[:, 0])]
    hv, best = 0.0, ref[1]
    for x, y in Y:
        if y < best:
            hv += (ref[0] - x) * (best - y)
            best = y
    return float(hv)


def greedy_diverse_batch(scores, features, k, min_dist):
    """Lower score = better. features: normalized composition/structure descriptors."""
    chosen = []
    for i in np.argsort(scores):
        if all(np.linalg.norm(features[i] - features[j]) >= min_dist for j in chosen):
            chosen.append(int(i))
        if len(chosen) == k:
            break
    return chosen
```

Batch policy (example; tune per campaign):

- **About 60% exploitation:** highest P(feasible) × predicted objective, or the largest predicted hypervolume improvement over the *verified* front.
- **About 30% exploration:** highest predictive uncertainty among feasible-looking candidates, or candidates from under-sampled chemical systems.
- **About 10% baseline:** the database-screening or substitution baseline, so the value of the generator can be measured.
- Apply `greedy_diverse_batch` within each share.

[EXPERT REVIEW NEEDED: exploration share and diversity distance appropriate for a given surrogate error level and budget]

Hypervolume and Pareto fronts used for decisions must be computed from **DFT-verified** values. Predicted fronts are for acquisition only.

### Workflow 5: DFT verification, failures, and model update

1. Run DFT on the batch with the campaign's fixed input set and a hull updated with all previous verified entries ([high-throughput-dft](../../electronic-structure/high-throughput-dft/SKILL.md)).
2. Record every outcome in the ledger, including non-convergence, symmetry change on relaxation, and magnetic-ordering issues.
3. Recompute the hull and the E_hull of *all* verified candidates; earlier "stable" entries can be displaced.
4. **Calibrate:** compare predicted against DFT E_hull and properties for the batch. Update the uncertainty calibration (e.g. a per-family scale factor on ensemble spread).
5. **Retrain** surrogates on the versioned union of data. Evaluate with leakage-aware holdouts by chemical system and prototype ([surrogate-validation](../surrogate-validation/SKILL.md)). Freeze and hash the training set, weights, hull, and thresholds for the round.
6. **Human checkpoint:** approve retraining and the next round's allocation.

Failed calculations are informative. They expose generator failure modes, pipeline problems, and regions where surrogates extrapolate. Exclude them from training labels only with a recorded reason, and always keep them in the ledger.

### Workflow 6: Termination, experimental prioritization, and reporting

```python
# Execution-verified (numpy 2.5.2). Advisory only; a human makes the decision.
def should_stop(history, budget_left, k=2, min_hit_rate=0.05, min_hv_gain=0.01):
    """history: per-round dicts with verified 'hit_rate' and 'hypervolume'."""
    reasons = []
    if budget_left <= 0:
        reasons.append("budget exhausted")
    if len(history) >= k and all(h["hit_rate"] < min_hit_rate for h in history[-k:]):
        reasons.append(f"hit rate < {min_hit_rate} for {k} rounds")
    if len(history) > k:
        base = history[-k - 1]["hypervolume"]
        gain = (history[-1]["hypervolume"] - base) / max(abs(base), 1e-12)
        if gain < min_hv_gain:
            reasons.append(f"verified hypervolume gain {gain:.3f} < {min_hv_gain} over {k} rounds")
    return bool(reasons), reasons
```

**Other stopping signals:**

- surrogate error on new rounds no longer decreasing;
- novelty collapsing (generated candidates increasingly match earlier rounds);
- the shortlist already exceeds experimental capacity.

**Experimental shortlist:** take DFT-verified candidates and also require:

- phonon and elastic stability;
- a disorder review (similar cations on distinct sites);
- alternative magnetic orderings;
- an r²SCAN or hybrid spot check where the band gap matters;
- plausible precursors and synthesis conditions.

A human domain expert approves the list.

**Final report** must include:

- ledger-derived counts per tier and per source, including the baseline;
- hit rates per submitted and per converged calculation;
- verified Pareto fronts per round;
- leakage-aware surrogate metrics;
- the full provenance bundle;
- an explicit statement of which candidates reached tier 3, if any.

## Common Failure Modes

| Failure | Symptom | Likely Cause | Diagnostic | Fix |
|---------|---------|--------------|------------|-----|
| Tier conflation | Headline "discoveries" include predicted-only candidates | Counts not derived from tiered ledger | Recompute counts from ledger tiers | Report tiers separately; ledger as single source of truth |
| Exploitation collapse | Later rounds sample one chemical family | No exploration share or diversity constraint | Composition diversity per round | Reserve exploration budget; diverse batches |
| Uncalibrated uncertainty | Acquisition picks confidently wrong candidates | Raw ensemble spread used as std | Coverage of DFT outcomes by predicted intervals | Recalibrate per family each round |
| Stale hull | Previously stable candidates displaced | Hull not updated with campaign entries | Recompute E_hull for all verified entries | Update hull every round |
| Leakage-inflated surrogate | Retrained model looks accurate, misses next round | Substitution siblings in train and test | Chemsys/prototype holdout metrics | Leakage-aware evaluation |
| Dropped failures | Hit rates look high; pipeline problems hidden | Failed DFT excluded from counts | Compare submitted vs converged counts | Keep failures; report both hit-rate definitions |
| No baseline | Cannot tell if the generator helps | Only one candidate source | Per-source verified yields | Keep a database/substitution baseline share |
| Predicted Pareto front used for claims | Reported trade-offs not reproducible | Decisions on predicted objectives | Recompute front from DFT values | Use verified values for claims and termination |
| Inconsistent settings across rounds | Round-to-round trends meaningless | Changed functional, U values, or thresholds | Diff the frozen round specifications | Freeze settings; re-verify if they must change |
| Over-automation | Implausible candidates sent to experiment | No human checkpoint | Audit approvals in the ledger | Mandatory expert approval at shortlists |

## Best Practices

- Freeze the campaign specification (objective, constraints, design space, sources, budgets, checkpoints) before round 0, and version any change.
- Make the tiered ledger the only source of reported counts.
- Keep a baseline candidate source in every round so the generator's value is measurable.
- Calibrate surrogate uncertainty on the campaign's own DFT outcomes before letting it drive acquisition.
- Split each batch into exploitation, exploration, and baseline shares, with diversity constraints.
- Update the hull and re-evaluate all verified candidates each round.
- Treat failed calculations as data. Record reasons and report both hit-rate definitions.
- Use verified Pareto fronts and hypervolume for claims and stopping decisions.
- Keep humans at the design-space, allocation, retraining, and experimental-shortlist checkpoints.

## Integration with Other Skills

- **[mattergen-inverse-design](../../generative-matter/mattergen-inverse-design/SKILL.md):** Property-conditioned generative candidate source and its guidance trade-offs.
- **[gnome-materials-discovery](../gnome-materials-discovery/SKILL.md):** Substitution and random-search candidate sources, ensemble GNN screening, and hull-update practice.
- **[crystal-candidate-validation](../../generative-matter/crystal-candidate-validation/SKILL.md):** Validation gate from raw candidate to DFT-prioritized structure in every round.
- **[mattersim-workflow](../../ml-interatomic-potentials/mattersim-workflow/SKILL.md):** ML-potential relaxation and energy triage in the screening stage.
- **[bayesian-optimization](../bayesian-optimization/SKILL.md):** Formal acquisition functions (qEHVI, constrained and multi-fidelity BO) for continuous or categorical design spaces.
- **[surrogate-validation](../surrogate-validation/SKILL.md):** Leakage-safe splits, calibration, and applicability-domain checks for retrained surrogates.
- **[gaussian-process-materials](../gaussian-process-materials/SKILL.md):** Calibrated uncertainty models for small verified datasets in early rounds.
- **[high-throughput-dft](../../electronic-structure/high-throughput-dft/SKILL.md):** DFT verification with consistent input sets and error handling.
- **[reproducibility-workflow](../../scientific-data/reproducibility-workflow/SKILL.md):** Versioning and hashing of round specifications, datasets, models, and hulls.

## Key References

1. Lookman, T., Balachandran, P. V., Xue, D., & Yuan, R. (2019). *Active learning in materials science with emphasis on adaptive sampling using uncertainties for targeted design.* npj Computational Materials, 5, 21. https://doi.org/10.1038/s41524-019-0153-8
2. Merchant, A., et al. (2023). *Scaling deep learning for materials discovery.* Nature, 624, 80-85. https://doi.org/10.1038/s41586-023-06735-9
3. Zeni, C., et al. (2025). *A generative model for inorganic materials design.* Nature, 639, 624-632. https://doi.org/10.1038/s41586-025-08628-5
4. Riebesell, J., et al. (2025). *A framework to evaluate machine learning crystal stability predictions.* Nature Machine Intelligence, 7, 836-847. https://doi.org/10.1038/s42256-025-01055-1
5. Bartel, C. J., et al. (2020). *A critical examination of compound stability predictions from machine-learned formation energies.* npj Computational Materials, 6, 97. https://doi.org/10.1038/s41524-020-00362-y
6. Leeman, J., et al. (2024). *Challenges in High-Throughput Inorganic Materials Prediction and Autonomous Synthesis.* PRX Energy, 3, 011002. https://doi.org/10.1103/PRXEnergy.3.011002
7. Jain, A., et al. (2013). *Commentary: The Materials Project: A materials genome approach to accelerating materials innovation.* APL Materials, 1, 011002. https://doi.org/10.1063/1.4812323
