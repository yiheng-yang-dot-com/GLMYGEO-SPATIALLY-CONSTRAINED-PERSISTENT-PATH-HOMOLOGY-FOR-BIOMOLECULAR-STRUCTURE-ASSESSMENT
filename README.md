# GLMYgeo

**How Spatial Overlap of Molecular Contacts Shapes Persistent Path Homology**

GLMYgeo asks how long a molecular cycle remains open when every path used to fill it must have a common point of support. This repository contains the path-homology engine, the five experiments in the paper, and the measurements behind every panel. The zinc experiment tests the position of a shared coordination center. It uses a shell fit and local geometric features.

## Start here

Use Python 3.11. From the extracted repository root, install the numerical packages and replay the deposited scores.

```sh
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py all
```

The check command runs the algebra and prediction checks. The second also recomputes the cycle tests, the 3L0U comparison, and the three paired evaluations. Results go to `work/replay/`. Use `--out DIRECTORY` to choose another destination. These commands use the supplied inputs and start no training. Computing all five versions of the 3L0U contact graph takes longer than replaying the prediction tables.

| Scientific question | Command | Evidence |
|---|---|---|
| Which fillings need a common point? | `python reproduce.py geometry` | [Angle sweep](results/separation/rhombus.csv), [filtration](results/filtration/README.md) and [eight graphs](results/separation/path_chain_mechanism.json) |
| Which atoms account for the delay in 3L0U? | Same geometry command | [Oxygen choices and graph fillings](results/separation/junction.json) |
| Does the filtration change within-target RNA ranking? | `python reproduce.py rna` | [Matched fits](results/rna/matched_means.csv) and [paired differences](results/rna/matched_differences.csv) |
| Does refinement move a predicted ion closer? | `python reproduce.py zinc` | [Identical clusters](results/zinc/fixed_coordinates.csv) and [holdout](results/zinc/holdout_paired.csv) |
| How many poses must be inspected? | `python reproduce.py docking` | [First acceptable ranks](results/docking/first_hits.csv) and [paired comparisons](results/docking/paired_effects.csv) |

## Read the results

* **RNA.** The 17-variable comparison changes the filtration and uses CASP examples in both fits. The complete predictor adds statistical potentials and structural consensus. `external_targets.csv` reports RNArank coverage for all 42 CASP16 targets. It scores the 15 complete pools only.
* **Zinc.** The fixed-coordinate experiment holds scores, cluster assignments and weights constant. The 5 Å site test clusters false positives. The 1 Å holdout assigns each prediction to at most one ion. The three-residue subset overlaps the 59-structure collection.
* **Docking.** In the tables, `descriptors` is the direct ranker and `full` is the composite procedure. Each is evaluated on both bound and unbound poses. `ftdmp` is the released order of those same poses. In `paired_effects.csv`, Holm adjustment is given within each method pair and across all 120 comparisons.
* **Published values.** Entries labeled as published in the task comparison tables are literature context. The paired analyses use individual predictions and common reference labels. CS-PPH identifies the underlying spatial path representation in the data files.

## Ablations and sensitivity

* [RNA](results/rna/h1_sensitivity.csv) compares 17 inputs per fit on the same models. The [target measurements](results/rna/h1_persistence_targets.csv) and [partial rank correlations](results/rna/h1_persistence_summary.csv) examine the dependence on interval count. Removing cross-edition hits here restricts test targets after prediction. The separate training exclusion is documented in the RNA protocol.
* [Zinc](results/zinc/fixed_tolerances.csv) varies the matching tolerance without moving any predictions. [Shared-ion errors](results/zinc/shared_errors.csv) fix the assignment at 1 Å. [Coordination examples](results/zinc/coordinate_examples.json) include orientations, atomic contacts and the three coordinate readouts.
* [Docking](results/docking/budget_sensitivity.csv) varies the inspection budget. [RMSD cutoffs](results/docking/rmsd_sensitivity.csv) and [continuous errors](results/docking/top10_rmsd.csv) fix the budget at ten.

## Rebuild the figures

Run `python reproduce.py figures` with MATLAB on the path. This command updates `figures/kernel.csv` and writes to [figures/plots](figures/plots) independently of `--out`. The [figure guide](figures/README.md) lists the source of each panel and the commands for regenerating the molecular views in PyMOL.

## Refit the models

Use a Linux compute node and follow the instructions for [RNA](experiments/rna/README.md), [zinc](experiments/zinc/README.md), or [docking](experiments/docking/README.md). These are separate from the replay commands. Use a fresh `CSW_WORK` directory and the inputs supplied with the article. The 372 MB docking input archive ships in the full reproducibility ZIP under `results/docking/inputs/`. It is excluded from the Git source distribution. Leave `CSW_CORRECTIONS` unset when using the packaged inputs.

* [Data and external sources](data/README.md) lists coordinate collections, split identifiers and dependencies for rebuilding features.
* [Feature extraction](experiments/features/README.md) describes the direct calculation from coordinates and the equivalent use of cached path events.
* [Core implementation](cspph/core.py) computes atomic supports and persistent path homology. [Independent checks](tests/check_filtration.py) compare these calculations with explicit boundary spaces.

The cluster fits used Python 3.11.5, NumPy 1.24.3, SciPy 1.11.1, pandas 2.0.3, PyArrow 11.0.0, scikit-learn 1.3.0, LightGBM 4.7.0, gemmi 0.7.1, Numba 0.57.1 and Biopython 1.88. PyMOL and MATLAB are separate figure tools. Model fits may differ across numerical libraries.
