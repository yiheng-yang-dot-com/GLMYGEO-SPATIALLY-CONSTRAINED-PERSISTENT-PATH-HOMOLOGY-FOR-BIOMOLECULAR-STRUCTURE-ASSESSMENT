# Figures and source data

The vector plots use MATLAB. The molecular panels use ray-traced PyMOL views. Run `python reproduce.py figures` in the repository root to regenerate the normalized curves and nine PDF plates from the supplied tables and molecular views. The plots use the deposited results, so a replay in a separate directory leaves the figures unchanged.

| Plate | Inputs | Reading the figure |
|---|---|---|
| [1. Filtration](plots/filtration.pdf) | `results/separation/rhombus.csv`, `results/filtration/*.parquet`, `results/separation/path_chain_mechanism.json` | Compare the two orientations at identical positions. The dashed circles are minimum enclosing circles. The molecular curves divide the difference of finite Betti counts by all cycle births. |
| [2. RNA junction](plots/junction.pdf) | `data/trna_3l0u/`, `results/separation/junction.json` | Crystal and prediction share the U39 frame. Panels d and e distinguish local oxygen choice from whole-graph filling. |
| [3. RNA ranking](plots/ranking.pdf) | `results/rna/h1_persistence_targets.csv`, `h1_targets.csv`, `target_ranking.csv` | Each point represents one target. The two upper panels distinguish a structural association from prediction. |
| [4. Zinc](plots/coordination.pdf) | `9g0j.cif.gz`, `12um.cif.gz`, `results/zinc/coordinate_examples.json`, `fixed_ions.csv`, `fixed_tolerances.csv` | Three centers for each displayed site. The reference ion orients the donor-plane normal for illustration after prediction. |
| [5. Docking](plots/docking.pdf) | `results/docking/budget_sensitivity.csv`, `top10_rmsd.csv` | All 47 targets in each condition. The lower panels compare minimum ligand RMSD at fixed budget. |
| [S1. RNA controls](plots/rna_controls.pdf) | `results/rna/h1_sensitivity.csv`, `matched_differences.csv` | Intervals resample groups of target identifiers. |
| [S2. Zinc controls](plots/zinc_controls.pdf) | `12um.cif.gz`, `results/zinc/zinc_predictions.json`, `holdout_paired.csv` | Detection and shared-ion distances are paired separately. |
| [S3. Pose selection](plots/pose_selection.pdf) | `data/docking/1AZP/`, `results/docking/unbound_gains.csv` | Superpose protein Cα atoms for display. The ligand RMSDs come from the FTDMP release. |
| [Graphical abstract](plots/toc.pdf) | Junction scene and full-graph pairwise and common filling times | Crystal and predicted tRNA shown in the same frame. |

## Rebuild molecular views

Use a Python environment with PyMOL and NumPy. The coordinate and scene data are included. Running the following from the repository root refreshes the molecular panels before the MATLAB export.

```sh
python figures/render_context.py
python figures/render_junction.py
python figures/render_sites.py
python figures/render_zinc.py
python figures/render_docking.py
python reproduce.py figures
```

The two coordinate examples can also be regenerated with `python experiments/zinc/coordinate_examples.py --output work/examples`. The deposited structures are available as [9G0J](https://www.rcsb.org/structure/9G0J), [12UM](https://www.rcsb.org/structure/12UM) and [3L0U](https://www.rcsb.org/structure/3L0U). The atom labels in MATLAB are registered to the saved views. Check them again if changing a camera.
