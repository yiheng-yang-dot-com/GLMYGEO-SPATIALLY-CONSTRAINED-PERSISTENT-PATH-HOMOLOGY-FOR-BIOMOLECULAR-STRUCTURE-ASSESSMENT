# Zinc-site detection and localization

## Reproduce the comparisons

Run from the repository root. The split check verifies the structure lists. The second command writes results to `work/replay/zinc/`, leaving the deposited tables intact.

```sh
python experiments/zinc/study_splits.py
python reproduce.py zinc
```

For separate holdout counts by method, run `python experiments/zinc/evaluate_site_detection.py`. The comparators include [BioMetAll](https://doi.org/10.1021/acs.jcim.0c00827), [Metal1D and Metal3D](https://doi.org/10.1038/s41467-023-37870-6), [PinMyMetal](https://doi.org/10.1038/s41467-025-57637-5), [AllMetal3D](https://doi.org/10.1101/2025.02.05.636627) and [ZincSight](https://doi.org/10.1002/pro.70350). The [MIB](https://doi.org/10.1021/acs.jcim.6b00407) row is a published comparison on 57 structures.

| Output | Estimand and sample |
| --- | --- |
| `holdout_recovery.csv`, `holdout_paired.csv` | One-to-one matches on 32 structures and 86 sites at 1 Å. The 0.5 and 2 Å checks use the same calls. |
| `fixed_coordinates.csv` | Replace the final coordinates within the same predicted clusters in all three evaluations. |
| `fixed_ions.csv` | All 86 reference ions on the 32-structure holdout, with independent assignments at 1 Å and distances to the nearest predicted point. |
| `fixed_tolerances.csv` | Repeat both assignments from 0.25 to 2.00 Å in 0.05 Å steps using the same 80 clusters. |
| `metal3d_comparison.csv` | The 59 Metal3D structures and all 189 reference sites. Each set of point predictions is scored by site recovery at 5 Å and by assignment at 5 and 1 Å. |
| `merging_sensitivity.csv` | On those 59 structures, vary the clustering diameter and centroid weights while retaining the fitted scores. |
| Standard output of `validation_sensitivity.py` | Calibration with and without 2Q4Z on the 70-structure validation set. |

The paired intervals use 10,000 draws of whole structures with replacement and seed 0. Each draw uses the same structures for all methods and pools the counts before computing F1. Differences subtract the comparator from GLMYgeo. The 2.5th and 97.5th percentiles give unadjusted 95% intervals conditional on the fitted predictions. Mean error differences use sites recovered independently by both methods. The `error_draws` column counts draws with shared hits. The `delete_*` columns summarize the 32 F1 differences obtained by omitting each structure once.

### Isolating the coordinate estimate

The coordinate comparison holds classifier scores, validation cutoff, candidate identities, cluster assignments and squared probability weights fixed. We form complete-linkage clusters on the refined candidates and verify their weighted centers against the deposited predictions. We then substitute each candidate's local centroid before averaging within the original cluster. This comparison measures the final position estimate conditional on candidate generation and selection.

The centroid averages the protein N, O and S atoms within 3 Å of the refined candidate. An empty neighborhood uses the four nearest such atoms. A structure containing fewer than four such atoms retains its candidate coordinates. The two procedures match independently to the same reference sites. Mean and median distances in the paired table cover the intersection of their hits. The F1 difference includes all calls and all reference sites. The separate centroid procedure in `ablation_table.csv` also changes training, voting features and suppression.

In `fixed_ions.csv`, `structure` and `ion` identify the PDB entry and one-based position in the archived reference list. The coordinates describe the reference ion. The `status` field records which methods assigned a point within 1 Å. An empty `*_error_A` indicates an unmatched ion. Each `*_nearest_A` gives the closest prediction in that structure at any distance and stays empty for structures with zero calls. The tolerance sweep recomputes both assignments from scratch at each radius. Pooled F1 equals twice the hit count divided by 166.

At 1 Å refinement recovers all 64 ions matched by the centroid and five more across 31LP, 9FLM, 9G0J and 9ZSC. For the shared ions, the 90th percentile of error drops from 0.830 to 0.436 Å and the number above 0.5 Å drops from 21 to 5. The marginal medians are 0.242 and 0.264 Å, respectively. The median of the individual differences (`delta_A`, refined minus centroid) is −0.063 Å. To check sensitivity to single structures, remove each PDB entry in turn and average the remaining shared-ion differences. These 32 means range from −0.155 to −0.104 Å.

### Metal3D source data

The point archive `metal3d_probes.json` derives from the [Metal3D data release](https://doi.org/10.5281/zenodo.7594085) by S. L. Dürr, A. Levy and U. Rothlisberger (MIT license). Download `supporting_data.zip` to regenerate the coordinates.

```sh
python experiments/zinc/metal3d_comparison.py --source supporting_data.zip --output work/grids
```

The extractor reads the released voxel maps and follows [find_unique_sites](https://github.com/lcbc-epfl/metal-site-prediction/blob/main/Metal3D/utils/helpers.py). It clusters voxels above each cutoff by complete linkage at 7 Å and computes a probability-weighted center. A singleton retains its coordinate. The 0.75 comparison and the 0.10, 0.25, 0.50 and 0.90 checks use no reference coordinates during extraction. The program also reads the Metal1D XYZ files and BioMetAll probes. The release lacks BioMetAll probe files for 1JCC, 2HBA, 4U4T and 5ZIY. Those four structures contribute zero predictions. The extraction checks every reference against the released PDB files.

The [published Metal3D analysis](https://doi.org/10.1038/s41467-023-37870-6) evaluates probability near known sites. Its reported counts appear separately in `main_comparison.csv`. Here the site rule counts every reference with a prediction strictly within 5 Å, allows shared predictions, and clusters unmatched predictions by Ward linkage at 5 Å. Assignment allows each prediction and reference at most once within the stated tolerance and counts every unmatched prediction.

The merging analysis uses the GLMYgeo cutoff 0.44 with squared probability weights at 2.5 and 7 Å, then the Metal3D extraction rule with linear weights at 7 Å. A separate sensitivity analysis chooses one cutoff per setting by maximizing 1 Å assignment F1 over the 70 validation structures. All settings are reported.

## Refit GLMYgeo

Use the 23,890 archived candidates to reproduce model fitting.

```sh
python experiments/zinc/candidate_archive.py
python experiments/zinc/zinc_report.py
python experiments/zinc/zinc_ablations.py
```

The NPZ file includes 64 candidate features, training labels as site coordinates, motifs, control descriptors and local centroids. Each structure has a row in `pid` and `split`. Offsets index variable-length coordinates. Candidate-level arrays share `pts_offsets`. The report and ablations use the same classifiers, seeds and operating rules. Outputs are in `work/zinc/report` and `work/zinc/results`. Set `CSW_WORK` to choose another working directory. Use `evaluate_site_detection.py --report-dir work/zinc/report` for the regenerated holdout scores.

To rebuild from coordinates, follow `data/README.md`, using lowercase IDs for ion mmCIF files, uppercase IDs for assembly mmCIF and test PDB files. Use a fresh working directory. Run `zinc_pipeline.py` **instead of** `candidate_archive.py`, followed by the same reporting and ablation scripts. With structures available, `candidate_archive.py --verify-sample` checks the first, middle and last ID of each ordered split. The study environment used NumPy 1.24.3, SciPy 1.11.1, scikit-learn 1.3.0, LightGBM 4.7.0, gemmi 0.7.1, pandas 2.0.3 and Numba 0.57.1.

## Data and model

The [candidate generator](zinc_pipeline.py) considers histidine ring flips following [Mechtinger et al.](https://doi.org/10.1002/pro.70350). See the [data guide](../../data/README.md) for coordinate sources and the archived split.

`study_splits.json` lists the final 741 unique PDB entries. The archived MMseqs2 columns are query, target, identity, query coverage and target coverage. The chain screen removed 14 training entries at identity ≥0.30 and coverage ≥0.50 on either side. Enforcing unique PDB IDs across sources removed another 19 training records. Test and validation take priority, followed by Metal3D training and ion training. The final training set has 389 Metal3D and 191 ion structures. Both site-level evaluations use 70 validation structures. The separate holdout uses the 44 ion validation structures.

The model averages LightGBM and histogram gradient boosting over three seeds for each of two label definitions. The two-residue definition uses positive/negative radii of 1.55/4.50 Å. The three-residue definition uses 1.25/4.00 Å. The second classifier contributes 0.50 for the 189 sites, 1.00 for the three-residue subset and 0.70 for the holdout. The first weight follows the earlier precision-constrained calibration. The other two are fixed design settings. Each validation search considers complete-linkage radii 2.5 and 3 Å, thresholds 0.10–0.90 by 0.02 and 0.91–0.99 by 0.005. The all-site precision constraint (≥0.935) selects the same point as unconstrained validation F1 for the complete model.

## Reading the tables

* The 189- and 86-site scores count recovered references and clustered false positives. Error is the mean distance to the nearest prediction among recovered sites. The low-cutoff ranking and clustered-threshold PR integrals are reported separately. Published results are literature references. The MIB denominator covers 57 structures and 172 sites.
* Holdout scores use a maximum-cardinality assignment within 1 Å, minimizing total distance among tied assignments. Error in the table is the median over matched pairs. The paired report uses the intersection of reference sites matched by GLMYgeo and Metal3D.
* The holdout archive supplies scored probes for BioMetAll and the four released models. Thresholds maximize validation F1. The Metal1D map uses 211 readable legacy PDBs in the 213-entry ion training fold. Two entries (7Z6T, 7QC8) lacked a legacy file. The voxel CNN uses the 213-entry fold. Their selected predictions are archived at 0.75 and 0.60 (epoch 4), respectively. These two rows replay the final assignments.
* The centroid ablation also removes the vote features and replaces clustering with suppression at 1.5 Å. Its effect measures the combined change. The [five filtrations](../../cspph/topological_controls.py) use the four nearest N, O or S atoms. The edge and two-step distance summary uses up to eight such atoms. Each control supplies eight features.
