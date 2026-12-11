# Cross-Skill Map

This document summarizes how skills connect across pillars in realistic research workflows. It is maintained manually. The authoritative per-skill links are the `Integration with Other Skills` sections inside each `SKILL.md`, and `scripts/check_crossrefs.py` verifies that those links resolve.

For objective-driven sequences of skills, see [research-workflows.md](research-workflows.md).

---

## How to read this map

Each table lists a source skill and the skills it connects to. The connection type is one of:

- **prerequisite:** must be done first;
- **feeds into:** its outputs become inputs downstream;
- **validates:** provides an independent check;
- **cross-cuts:** applies throughout.

Paths are relative to `skills/`.

---

## Electronic structure → potentials, thermodynamics, discovery

### `electronic-structure/vasp-workflow`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `electronic-structure/dft-convergence` | prerequisite | Cutoff and k-point convergence before production runs |
| `electronic-structure/dft-dataset-generation` | feeds into | DFT energies, forces and stresses form MLIP training data |
| `ml-interatomic-potentials/active-learning-mlp` | feeds into | DFT single points are the oracle for active learning |
| `electronic-structure/high-throughput-dft` | feeds into | Standardized input sets for screening campaigns |
| `scientific-data/reproducibility-workflow` | cross-cuts | Pseudopotentials, inputs and code versions must be versioned |

### `electronic-structure/high-throughput-dft`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `generative-matter/crystal-candidate-validation` | validates | DFT verification on a compatible hull is the decisive stability step |
| `surrogate-active-learning/materials-discovery-closed-loop` | feeds into | DFT outcomes update surrogates and the campaign ledger |
| `surrogate-active-learning/multi-fidelity-bayesian-optimization` | feeds into | DFT levels act as fidelities in cost-aware optimization |

---

## Machine-learned potentials

### `ml-interatomic-potentials/mace-training` and related training skills

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `ml-interatomic-potentials/mlp-validation` | validates | Energies, forces, EOS, phonons and MD stability before use |
| `ml-interatomic-potentials/mlp-to-lammps` | feeds into | Deployment in production MD |
| `atomistic-md/lammps-workflow` | feeds into | Validated potentials drive large-scale MD |
| `scientific-data/atomic-pdf-analysis` | validates | Simulated local structure compared with experimental PDFs |

### `ml-interatomic-potentials/mattersim-workflow` and `ml-interatomic-potentials/universal-potentials`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `ml-interatomic-potentials/matbench-discovery-workflow` | validates | Stability-classification performance, not only energy error |
| `generative-matter/crystal-candidate-validation` | feeds into | Pre-relaxation and energy triage of candidates |
| `generative-matter/mattergen-inverse-design` | feeds into | MatterGen's evaluation pipeline relaxes with MatterSim |

---

## AI-driven materials discovery

### `surrogate-active-learning/materials-discovery-closed-loop`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `generative-matter/mattergen-inverse-design` | feeds into | Property-conditioned candidate generation |
| `surrogate-active-learning/gnome-materials-discovery` | feeds into | Substitution and search candidates; ensemble screening |
| `generative-matter/crystal-candidate-validation` | prerequisite | Validation gate in every round |
| `surrogate-active-learning/multi-fidelity-bayesian-optimization` | feeds into | Allocation across ML, DFT and experiment |
| `scientific-data/xrd-rietveld-workflow` | validates | Experimental confirmation of shortlisted candidates |

---

## Thermodynamics and microstructure

### `thermodynamics-calphad/calphad-workflow`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `phase-field-microstructure/calphad-phase-field-coupling` | feeds into | Gibbs energies and potentials enter KKS or grand-potential models |
| `continuum-modeling/crystal-plasticity-workflow` | feeds into | Phase stability informs active phases and slip systems |

### `phase-field-microstructure/phase-field-workflow`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `phase-field-microstructure/pinns-mpf-workflow` | feeds into | Reference equations and benchmarks for multiphase PINNs |
| `phase-field-microstructure/pinn-phase-neural-integrator` | feeds into | Discrete operators for neural time integration |
| `scientific-ml/fourier-neural-operator` | feeds into | Training data for operator surrogates |
| `scientific-ml/deeponet-workflow` | feeds into | Training data for operator surrogates |
| `phase-field-microstructure/neural-microstructure-validation` | validates | Grain, event and constraint metrics for any neural solver |
| `phase-field-microstructure/inverse-phase-field-modeling` | feeds into | Forward models for parameter identification |

### `phase-field-microstructure/ebsd-microstructure-reconstruction`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `phase-field-microstructure/phase-field-workflow` | feeds into | Measured initial conditions via order-parameter assignment |
| `continuum-modeling/crystal-plasticity-workflow` | feeds into | Grain geometry and orientations for CP simulations |
| `continuum-modeling/rve-homogenization-workflow` | feeds into | Measured or statistically matched RVEs |

---

## Continuum mechanics

### `continuum-modeling/rve-homogenization-workflow`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `continuum-modeling/crystal-plasticity-workflow` | prerequisite | Grain-level constitutive behaviour inside polycrystal RVEs |
| `continuum-modeling/fem-multiphysics` | feeds into | Effective properties for component-scale models |
| `continuum-modeling/fatigue-analysis-workflow` | feeds into | Local field statistics for fatigue-indicator parameters |

---

## Experimental characterization

### `scientific-data/xrd-rietveld-workflow`

| Connected skill | Connection type | Why it matters |
|---|---|---|
| `scientific-data/atomic-pdf-analysis` | validates | Local order and disorder beyond the average structure |
| `generative-matter/crystal-candidate-validation` | validates | Experimental evidence tier for predicted structures |
| `scientific-data/pymatgen-analysis` | prerequisite | Structure handling and diffraction simulation |

---

## Cross-cutting skills

- `scientific-data/reproducibility-workflow`: versioning of data, models, inputs and environments in every pathway.
- `scientific-data/scientific-visualization`: reproducible figures for results and diagnostics.
- `surrogate-active-learning/surrogate-validation`: leakage-safe validation and calibration for every surrogate.

---

## Maintenance

When a new skill is added, update the relevant table here only if it changes a major pathway. The per-skill `Integration with Other Skills` sections remain the authoritative link record. Mention planned skills in prose only until they exist.
