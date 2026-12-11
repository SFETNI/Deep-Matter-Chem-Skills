# Roadmap

This roadmap describes where Deep Matter Chem Skills stands and where it is heading. It deliberately contains **no release dates**: skills are added when they meet the repository's quality bar, not on a schedule.

The authoritative, always-current list of skills is the generated [skill catalog](docs/skills-catalog.md), produced by `scripts/generate_catalog.py`. Counts in the README status block are generated from the same source.

---

## Where the library stands

- **Historical release:** v0.2 was a reference-audited release of 52 skills. That audit covered the 52-skill snapshot only.
- **Current development catalog:** it extends v0.2 with further skills. Their references were verified when each skill was authored, but the expanded catalog has **not** undergone a single comprehensive re-audit.
- **Maturity:** every skill is currently at `draft` maturity (see [docs/maturity-model.md](docs/maturity-model.md)). No skill is `validated` or `flagship` yet. `draft` means structurally complete and usable with care, with `[EXPERT REVIEW NEEDED]` markers flagging claims that still need domain review.
- **Navigation:** [docs/research-workflows.md](docs/research-workflows.md) groups existing skills into research pathways; [docs/cross-skill-map.md](docs/cross-skill-map.md) summarizes how pillars connect.

### Existing coverage by pillar

| Pillar | Current scope (see catalog for the full list) |
|---|---|
| `electronic-structure` | VASP, Quantum ESPRESSO, CP2K, AiiDA, DFT convergence, phonons, surfaces, defects, EOS fitting, high-throughput DFT, DFT dataset generation |
| `atomistic-md` | LAMMPS, GROMACS, force fields, equilibration, free energy, enhanced sampling, coarse-grained and reactive MD, trajectory analysis |
| `ml-interatomic-potentials` | MACE, NequIP, universal potentials, MatterSim, fine-tuning, active learning, uncertainty, validation, LAMMPS deployment, Matbench Discovery evaluation |
| `geometric-deep-learning` | Crystal and molecular property GNNs, MatGL |
| `scientific-ml` | PINNs, small-data ML, Fourier neural operators, DeepONet |
| `surrogate-active-learning` | Gaussian processes, Bayesian optimization, multi-fidelity BO, surrogate validation, GNoME-style discovery, closed-loop discovery |
| `generative-matter` | Crystal diffusion models, MatterGen inverse design, crystal candidate validation |
| `phase-field-microstructure` | Phase-field workflows, PINNs-MPF, PINN-Phase, neural microstructure validation, inverse phase-field modeling, CALPHAD coupling, EBSD reconstruction |
| `continuum-modeling` | FEM multiphysics, crystal plasticity, RVE homogenization, fatigue, fracture, creep |
| `thermodynamics-calphad` | CALPHAD workflows |
| `scientific-data` | ASE, pymatgen, materials databases, featurization, visualization, reproducibility, XRD/Rietveld, atomic PDF analysis |
| `cheminformatics` | Molecular featurization, molecular datasets, SMILES/SMARTS |
| `computational-chemistry` | Molecular quantum chemistry workflows |
| `electrochemistry-corrosion` | Battery materials, corrosion electrochemistry |
| `sustainability-lca` | Materials life-cycle assessment |

---

## Areas requiring expert review

These priorities come from the density of `[EXPERT REVIEW NEEDED]` markers and the consequence of errors. Reviews from domain specialists are the main path to promoting skills beyond `draft`.

| Area | Why review is needed |
|---|---|
| Atomistic MD (coarse-graining, GROMACS, reactive MD, force fields, equilibration) | Highest marker density; force-field- and system-dependent recommendations |
| Universal potentials and MLIP validation | Model-version-dependent accuracy claims and thresholds |
| Fracture, creep and fatigue mechanics | Material-dependent parameters and model-form choices |
| Computational chemistry and battery materials | Method choices with chemistry-dependent accuracy |
| AI materials discovery (MatterGen, GNoME-style, MatterSim, Matbench Discovery) | Fast-moving software and benchmarks; evidence-tier claims |
| Neural microstructure methods (PINNs-MPF, PINN-Phase, neural operators) | Preprint-based or recently published methods; scope boundaries |

A skill becomes a candidate for `validated` maturity when all of the following hold:

- its markers are resolved with sources;
- at least one workflow has been tested against the declared tool versions;
- a domain expert has reviewed it.

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Planned skills (not yet in the repository)

The names below are planning labels, not links. They become links only when the corresponding `SKILL.md` exists.

| Direction | Candidate skills |
|---|---|
| Reaction thermodynamics and kinetics | Cantera workflows, microkinetic modeling, transition-state theory and RRKM, reaction-network analysis |
| Advanced computational chemistry | Multireference methods, reaction-path searches (NEB, string methods), solvation models, excited states and spectroscopy |
| Electrocatalysis and electrochemistry | Computational hydrogen electrode, Butler–Volmer and microkinetic electrode models, explicit-solvent and constant-potential DFT |
| Molecular and crystal structure prediction | Evolutionary and random structure search (AIRSS, USPEX-style), molecular crystal packing |
| Experimental spectroscopy | EXAFS/XANES analysis, Raman and IR with computed references, XPS |
| Self-driving laboratory workflows | Robotic synthesis planning, automated characterization pipelines, human-in-the-loop decision protocols |
| Scientific foundation models | Evaluation, fine-tuning and failure analysis of foundation models for materials and molecules |
| Process modeling and sustainability | Techno-economic analysis, process simulation, LCA–process coupling |
| Multiscale uncertainty propagation | Propagating uncertainty from DFT through potentials, thermodynamics and microstructure to properties |
| Cheminformatics | Reaction informatics, retrosynthesis tools, molecular generative models |

---

## Long-term goals

- **Scale with depth:** grow toward roughly 100+ skills, while keeping governing equations, assumptions, diagnostics, and failure modes as the core of every skill.
- **Scientific connectivity:** document how outputs from one method become inputs to another, through research pathways and cross-skill maps.
- **Maturity progression:** promote reviewed skills to `validated`, and a small set of exemplar skills to `flagship`, according to the maturity model.
- **Executable evidence:** increase the share of workflows with execution-tested code against pinned tool versions.
- **Reference integrity:** periodically re-audit references across the full catalog, not only at release snapshots.
- **Community review:** make it straightforward for specialists to review, correct, and extend skills.

---

## History

- **v0.1 (initial sprint):** the original planning taxonomy, superseded by the pillar structure above.
- **v0.2:** reference-audited release of 52 skills.
- **Post-v0.2 development:** expansion in cheminformatics, continuum mechanics (crystal plasticity, fatigue, fracture, creep, homogenization), neural microstructure modeling, AI-driven materials discovery, operator learning, experimental structure characterization, and benchmarking.
