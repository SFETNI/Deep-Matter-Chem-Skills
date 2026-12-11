# Research Workflows

This page helps you find **combinations of skills for a scientific objective**. Each pathway lists the research objective, required inputs, a recommended sequence of skills, expected outputs, and the validation checkpoints that must be passed before results are trusted.

Pathways are starting points, not mandatory pipelines. Real projects enter and leave at different stages, and many loop back. Every skill remains `draft` maturity: treat the skills as structured support material, and keep domain review, convergence testing, and experimental validation in the loop.

- [1. AI-driven inorganic materials discovery](#1-ai-driven-inorganic-materials-discovery)
- [2. DFT-to-ML interatomic potential development](#2-dft-to-ml-interatomic-potential-development)
- [3. Thermodynamics-driven microstructure evolution](#3-thermodynamics-driven-microstructure-evolution)
- [4. Physics-informed neural microstructure modeling](#4-physics-informed-neural-microstructure-modeling)
- [5. Experimental microstructure to mechanical properties](#5-experimental-microstructure-to-mechanical-properties)
- [6. Computational and experimental crystal-structure validation](#6-computational-and-experimental-crystal-structure-validation)
- [7. Uncertainty-aware materials optimization](#7-uncertainty-aware-materials-optimization)

---

## The multiscale picture

![Multiscale materials modeling: conceptual workflow from discovery through atomistics, thermodynamics, microstructure and engineering properties to experimental validation, with feedback](assets/workflows/multiscale-materials-modeling.svg)

The pathways below are slices through this picture. Outputs at one scale become inputs at the next:

- energies and structures feed potentials and thermodynamics;
- thermodynamics feeds microstructure models;
- microstructures feed effective properties.

Experiments and higher-fidelity calculations recalibrate every scale.

---

## 1. AI-driven inorganic materials discovery

![AI-driven materials discovery loop with evidence tiers for predicted, DFT-verified and experimentally validated candidates](assets/workflows/ai-materials-discovery-loop.svg)

**Objective:** find new inorganic crystals that meet a target property and are thermodynamically plausible, and prioritize a few for synthesis.

**Required inputs:**

- target property and constraints;
- allowed chemistry and cell size;
- reference convex hull (database snapshot and correction scheme);
- DFT budget.

**Recommended sequence:**

1. [materials-discovery-closed-loop](../skills/surrogate-active-learning/materials-discovery-closed-loop/SKILL.md): campaign specification, ledger, and evidence tiers.
2. Candidate generation:
   - [mattergen-inverse-design](../skills/generative-matter/mattergen-inverse-design/SKILL.md);
   - [gnome-materials-discovery](../skills/surrogate-active-learning/gnome-materials-discovery/SKILL.md) for substitution and search;
   - background: [crystal-diffusion](../skills/generative-matter/crystal-diffusion/SKILL.md).
3. [crystal-candidate-validation](../skills/generative-matter/crystal-candidate-validation/SKILL.md): geometry, symmetry, deduplication, and novelty against databases *and* training corpora.
4. [mattersim-workflow](../skills/ml-interatomic-potentials/mattersim-workflow/SKILL.md) or [universal-potentials](../skills/ml-interatomic-potentials/universal-potentials/SKILL.md): pre-relaxation and energy triage.
5. [matbench-discovery-workflow](../skills/ml-interatomic-potentials/matbench-discovery-workflow/SKILL.md): check that the screening model classifies stability well for your chemistry.
6. [high-throughput-dft](../skills/electronic-structure/high-throughput-dft/SKILL.md) and [materials-databases-access](../skills/scientific-data/materials-databases-access/SKILL.md): DFT verification on a compatible hull.
7. [dft-phonons](../skills/electronic-structure/dft-phonons/SKILL.md): dynamical stability of shortlisted candidates.
8. [xrd-rietveld-workflow](../skills/scientific-data/xrd-rietveld-workflow/SKILL.md) and [atomic-pdf-analysis](../skills/scientific-data/atomic-pdf-analysis/SKILL.md): experimental confirmation, including disorder.

**Expected outputs:** a tiered ledger (predicted, DFT-verified, experimentally validated) and a prioritized shortlist with stability, property, and synthesis notes.

**Validation checkpoints:**

- novelty checked against the generator's training data;
- the hull recomputed each round including the campaign's own phases;
- the ML stability error calibrated on campaign DFT results;
- no "discovery" claim without stating the evidence tier;
- ordered predictions checked against possible disordered experimental phases.

---

## 2. DFT-to-ML interatomic potential development

**Objective:** build a validated machine-learned interatomic potential for a target chemistry and set of conditions.

**Required inputs:**

- target phases, defects, and temperature/pressure range;
- converged DFT settings;
- compute budget.

**Recommended sequence:**

1. [dft-convergence](../skills/electronic-structure/dft-convergence/SKILL.md), then [dft-dataset-generation](../skills/electronic-structure/dft-dataset-generation/SKILL.md).
2. Training or adaptation:
   - [mace-training](../skills/ml-interatomic-potentials/mace-training/SKILL.md) or [nequip-training](../skills/ml-interatomic-potentials/nequip-training/SKILL.md);
   - or fine-tune a universal model: [fine-tuning-mlp](../skills/ml-interatomic-potentials/fine-tuning-mlp/SKILL.md), [mattersim-workflow](../skills/ml-interatomic-potentials/mattersim-workflow/SKILL.md).
3. [active-learning-mlp](../skills/ml-interatomic-potentials/active-learning-mlp/SKILL.md) with [uncertainty-mlp](../skills/ml-interatomic-potentials/uncertainty-mlp/SKILL.md).
4. [mlp-validation](../skills/ml-interatomic-potentials/mlp-validation/SKILL.md): energies, forces, EOS, phonons, MD stability.
5. Deployment: [mlp-to-lammps](../skills/ml-interatomic-potentials/mlp-to-lammps/SKILL.md), [lammps-workflow](../skills/atomistic-md/lammps-workflow/SKILL.md).
6. [atomic-pdf-analysis](../skills/scientific-data/atomic-pdf-analysis/SKILL.md): compare simulated local structure with experiment where available.

**Expected outputs:** a versioned potential, a training-set manifest, a validation report, and a stated validity domain.

**Validation checkpoints:**

- DFT convergence documented;
- held-out validation by configuration family;
- phonons and EOS against DFT;
- MD stability at target conditions;
- deployment consistency between ASE and LAMMPS.

---

## 3. Thermodynamics-driven microstructure evolution

**Objective:** predict precipitation, solidification, or coarsening kinetics quantitatively for a real alloy.

**Required inputs:**

- assessed thermodynamic database (TDB) and licence;
- mobility or diffusivity data;
- interface energies;
- an initial microstructure (synthetic or measured).

**Recommended sequence:**

1. [calphad-workflow](../skills/thermodynamics-calphad/calphad-workflow/SKILL.md): equilibria and Gibbs energies.
2. [calphad-phase-field-coupling](../skills/phase-field-microstructure/calphad-phase-field-coupling/SKILL.md): KKS or grand-potential coupling, and thermodynamic-consistency tests.
3. [phase-field-workflow](../skills/phase-field-microstructure/phase-field-workflow/SKILL.md) and [fem-multiphysics](../skills/continuum-modeling/fem-multiphysics/SKILL.md): solver setup and convergence.
4. [ebsd-microstructure-reconstruction](../skills/phase-field-microstructure/ebsd-microstructure-reconstruction/SKILL.md): measured initial conditions and validation data.
5. [inverse-phase-field-modeling](../skills/phase-field-microstructure/inverse-phase-field-modeling/SKILL.md): calibrate uncertain kinetic or interface parameters.

**Expected outputs:** phase fractions, size distributions, and segregation profiles over time, with parameter uncertainty.

**Validation checkpoints:**

- homogeneous equilibrium and flat-interface tests reproduce CALPHAD;
- interface-width and mesh sensitivity;
- calibration and validation data kept separate;
- comparison with measured phase evolution.

---

## 4. Physics-informed neural microstructure modeling

![Physics-informed microstructure modeling: inputs, governing equations, deliberate solver selection among classical, PINN-based and neural-operator approaches, constraint checks and calibration](assets/workflows/physics-informed-microstructure.svg)

**Objective:** use neural solvers or surrogates for phase-field problems, and validate them rigorously against physical references.

**Required inputs:**

- governing equations and a converged classical reference solver;
- benchmark specification and acceptance criteria, fixed *before* scoring;
- training data or physics residuals.

**Recommended sequence:**

1. [phase-field-workflow](../skills/phase-field-microstructure/phase-field-workflow/SKILL.md): define equations and converge the reference.
2. Choose the method by question:
   - [pinns-mpf-workflow](../skills/phase-field-microstructure/pinns-mpf-workflow/SKILL.md): mesh-free multiphase PINNs;
   - [pinn-phase-neural-integrator](../skills/phase-field-microstructure/pinn-phase-neural-integrator/SKILL.md): neural time integration of a known operator;
   - [fourier-neural-operator](../skills/scientific-ml/fourier-neural-operator/SKILL.md) or [deeponet-workflow](../skills/scientific-ml/deeponet-workflow/SKILL.md): parametric operator surrogates;
   - background: [pinns-scientific-ml](../skills/scientific-ml/pinns-scientific-ml/SKILL.md).
3. [neural-microstructure-validation](../skills/phase-field-microstructure/neural-microstructure-validation/SKILL.md): grain matching, extinction timing, admissibility, persistence baseline, cohort statistics.
4. [inverse-phase-field-modeling](../skills/phase-field-microstructure/inverse-phase-field-modeling/SKILL.md): use validated surrogates for calibration, with identifiability analysis.

**Expected outputs:** a validated neural model with a stated envelope (equations, phase count, resolution, dimensionality) and fair cost accounting.

**Validation checkpoints:**

- the reference converged;
- prospective cases scored once with a frozen checkpoint;
- event metrics (survivor sets, extinction timing) besides field error;
- no claims outside the tested benchmark families.

---

## 5. Experimental microstructure to mechanical properties

**Objective:** predict effective and local mechanical behaviour from a measured microstructure.

**Required inputs:**

- EBSD maps (raw data plus acquisition metadata);
- single-crystal elastic and plastic parameters;
- macroscopic test data for validation.

**Recommended sequence:**

1. [ebsd-microstructure-reconstruction](../skills/phase-field-microstructure/ebsd-microstructure-reconstruction/SKILL.md): frames, segmentation sensitivity, export.
2. [rve-homogenization-workflow](../skills/continuum-modeling/rve-homogenization-workflow/SKILL.md): bounds, RVE size, boundary conditions.
3. [crystal-plasticity-workflow](../skills/continuum-modeling/crystal-plasticity-workflow/SKILL.md): constitutive calibration and texture evolution.
4. Downstream:
   - [fatigue-analysis-workflow](../skills/continuum-modeling/fatigue-analysis-workflow/SKILL.md);
   - [fracture-mechanics-workflow](../skills/continuum-modeling/fracture-mechanics-workflow/SKILL.md);
   - [creep-mechanics-workflow](../skills/continuum-modeling/creep-mechanics-workflow/SKILL.md);
   - [fem-multiphysics](../skills/continuum-modeling/fem-multiphysics/SKILL.md).

**Expected outputs:** effective stiffness and strength with realization spread, texture predictions, and local field statistics.

**Validation checkpoints:**

- orientation conventions round-tripped;
- RVE size and resolution converged over ensembles;
- stress measures converted before comparison;
- texture as well as stress–strain validated.

---

## 6. Computational and experimental crystal-structure validation

**Objective:** decide whether a computed or generated structure is present in a synthesized sample, and in what form.

**Required inputs:**

- candidate CIFs (DFT-relaxed or generated);
- powder diffraction and, ideally, total-scattering data;
- instrument calibration standards.

**Recommended sequence:**

1. [crystal-candidate-validation](../skills/generative-matter/crystal-candidate-validation/SKILL.md) and [pymatgen-analysis](../skills/scientific-data/pymatgen-analysis/SKILL.md): clean, symmetrize, and enumerate competing phases.
2. [xrd-rietveld-workflow](../skills/scientific-data/xrd-rietveld-workflow/SKILL.md): phase identification, staged Rietveld refinement, correlation analysis.
3. [atomic-pdf-analysis](../skills/scientific-data/atomic-pdf-analysis/SKILL.md): local order, disorder, and nanostructure.
4. [dft-phonons](../skills/electronic-structure/dft-phonons/SKILL.md) and [mattersim-workflow](../skills/ml-interatomic-potentials/mattersim-workflow/SKILL.md): check proposed distortions or ordering against computed stability.

**Expected outputs:** a classification of each candidate as present as predicted, present as a disordered or distorted variant, absent, or undetermined, with refined parameters and uncertainties.

**Validation checkpoints:**

- difference curves and correlation matrices inspected;
- instrument profile from a standard;
- functional lattice offsets accounted for;
- ordered versus disordered models tested explicitly;
- no uniqueness claims from fit quality alone.

---

## 7. Uncertainty-aware materials optimization

**Objective:** optimize a material or process objective under a limited budget, combining cheap and expensive information sources.

**Required inputs:**

- objective(s) and constraints;
- available fidelities with measured costs;
- an initial dataset.

**Recommended sequence:**

1. [gaussian-process-materials](../skills/surrogate-active-learning/gaussian-process-materials/SKILL.md) and [small-data-ml](../skills/scientific-ml/small-data-ml/SKILL.md): baseline surrogates with calibrated uncertainty.
2. [multi-fidelity-bayesian-optimization](../skills/surrogate-active-learning/multi-fidelity-bayesian-optimization/SKILL.md): pilot cost ratio and informativeness, benchmark MF against single-fidelity.
3. [bayesian-optimization](../skills/surrogate-active-learning/bayesian-optimization/SKILL.md): acquisition, constraints, and multiobjective search.
4. [surrogate-validation](../skills/surrogate-active-learning/surrogate-validation/SKILL.md): leakage-safe validation and calibration.
5. [materials-discovery-closed-loop](../skills/surrogate-active-learning/materials-discovery-closed-loop/SKILL.md): ledgers, stopping criteria, and human checkpoints.

**Expected outputs:** an optimized candidate verified at the target fidelity, with the cost history and a record of every evaluation, including failures.

**Validation checkpoints:**

- negative-transfer checks;
- recommendations verified at high fidelity;
- calibrated uncertainty;
- versioned data with fidelity labels.

---

## Using a pathway with an AI coding agent

Load the skills of the pathway step you are working on, not the whole pathway. For example:

```text
Read skills/phase-field-microstructure/calphad-phase-field-coupling/SKILL.md and
skills/thermodynamics-calphad/calphad-workflow/SKILL.md. Help me set up a KKS model for my
alloy. Preserve [EXPERT REVIEW NEEDED] markers and list the validation checkpoints I must pass.
```

See the [skill catalog](skills-catalog.md) for every skill and the [roadmap](../ROADMAP.md) for planned additions.
