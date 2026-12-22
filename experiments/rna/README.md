# RNA quality ranking

Run `python reproduce.py rna` for the archived score analyses. See [data sources](../../data/README.md) for the benchmark, statistical potentials and topology controls. The comparison with [lociPARSE](https://doi.org/10.1021/acs.jcim.4c01621) and [RNA3DCNN](https://doi.org/10.1371/journal.pcbi.1006514) uses values reported in [RNArank](https://doi.org/10.1038/s42003-026-09582-2), Supplementary Tables 4 and 5.

## Reproduce the paired comparisons

From the repository root, use `python experiments/rna/paired_ranking.py --out work/rna/comparisons`. The program reads the archived predictions and energies directly, without fitting models. For a refit, supply `--predictions "$CSW_WORK/rna/results"` after running the statistics script. The accompanying `target_ranking.csv` includes the signed and absolute correlations for every target. The file `paired_ranking.csv` reports the full score minus each alternative for mean absolute within-target Spearman correlation and the selected model's mean lDDT.

The common pools contain 6,680 CASP16 and 1,623 CASP15 submissions. The energies came from DFIRE-RNA, rsRNASP and the three-bead cgRNASP executables. The archived table contains their raw values. The comparison negates each energy, so lower energies rank first. There is no rescaling, calibration or training of the individual potentials. The full assessor uses information from those potentials plus other features and pool agreement. This compares practical scores under the same local labels and candidate sets. Literature rows in `main_comparison.csv` retain the authors' published evaluations.

All 24,909 energy values matched successful output rows. The diagnostic file records the score direction, number of G_OP3 atom-type warnings from DFIRE-RNA and exit codes in DFIRE-RNA, rsRNASP, cgRNASP order. The latter two programs return 6 after writing their result. There were 66 CASP15 and 1,535 CASP16 submissions with at least one warning. Their finite energies are retained for both the single-potential evaluation and the composite assessor. All models tied at the top of a pool have identical reference quality for that comparison.

We resample groups of targets jointly for each paired difference (10,000 draws, seed 301, percentile 95% intervals). Each target identifier has equal weight in the main mean, and a group carries its entire set of identifiers on each draw. The group assignments are those saved when the corresponding edition was used in training. The four CASP16 targets excluded from reverse training complete three additional groups, giving 25 groups for CASP16 and 11 for CASP15. The sensitivity rows omit R1255, R1256, R1281 and R0281 from the CASP16 evaluation using the archived cross-edition hit list. This changes no predictions. The paired table also gives an equally weighted group contrast and the range after omitting one group at a time. Intervals describe variation over these target groups, conditional on the fits.

## CASP15 reference choice

Run `python experiments/rna/reference_choices.py --out work/rna/references` to replay all 40 assignments of one reference per target. To rebuild the 3,108 individual lDDT values from coordinates, install Gemmi and append `--archive /path/to/CASP15_data.tar.gz` using the source archive with the `CASP15_native` and `CASP15_decoy` directories. For R1136, R1138 and R1149 the model chain 0 maps to reference chain A. Nucleotides correspond by chain, residue number, insertion code and residue name. Each reference C4′ pair within 30 Å contributes at thresholds of 1, 2, 4 and 6 Å. Missing model coordinates count as missed contacts. The score averages agreement within each nucleotide and then over nucleotides with at least one neighbor.

The maximum over the available reference scores **for each candidate** reproduces the archived CASP15 labels to within 0.000001 lDDT points. To test the effect of this choice, each assignment fixes the same reference for every candidate on R1136 (two choices), R1138 (two) and R1149 (ten). The other nine targets have one reference each. Predictions remain unchanged. Across the 40 assignments, the difference in mean absolute within-target Spearman correlation between GLMYgeo and rsRNASP ranges from 0.1738 to 0.1860. These extrema summarize reference choices, not sampling uncertainty.

## Refit the two cross-edition models

The input archive includes CASP15 and CASP16 candidate IDs, local lDDT labels, geometry, statistical potentials, physics descriptors, corrected CS-PPH descriptors, alternative topology features, C4′ similarity matrices and the training tables for 1,502 rsRNASP decoys. These inputs suffice for refitting. Raw PDBs and external potential executables are separate. Preserve the row and column order of the supplied tables.

The ranker reads `CSW_WORK/rna/base_tables/`, the target maps, labels and pool files under `CSW_WORK/rna/`, and `CSW_WORK/cspph_features/rna_cspph_features.parquet` or the corresponding individual files in `out_rna` and `out_decoy`. For incremental evaluation, point `CSW_CORRECTIONS` to the directory containing `rna.parquet` and `decoy.parquet` with the revised columns and all source structure IDs. Omit this variable if the feature engine already produced corrected descriptors.

From the repository root, unpack the trusted input archive in a fresh work directory. The pool matrices use Python pickle. Run the fits on a compute node.

```sh
export CSW_WORK="$PWD/work"
mkdir -p "$CSW_WORK"
tar -xzf results/rna/inputs/RNA_ranking_inputs.tar.gz -C "$CSW_WORK"
python experiments/rna/rna_features.py
python experiments/rna/rna_ranker.py
python experiments/rna/rna_statistics.py "$CSW_WORK/rna/results"
```

The ranking command can also run in parallel with `CASP_EDITION=15` and `CASP_EDITION=16`. Set `RNA_WORKERS` for concurrent inner fits or variants within an edition. Run the statistics command once both editions are complete.

Testing on the 42 CASP16 targets uses 1,623 CASP15 models and 1,502 rsRNASP decoys for training. Testing on the 12 CASP15 targets uses 5,999 CASP16 models and the same decoys. The latter training set excludes R1255, R1256 and R1281 from `c16_vs_c15_hits.tsv` and the corresponding prediction stage R0281. Inner folds group CASP stage labels R0xxx and R1xxx, reference variants of the same target and records sharing both a submission suffix and all 11 geometry values within one edition. Each rsRNASP target forms one group. The two training sets have 46 and 57 groups, respectively. Test summaries retain the released target IDs.

Five grouped inner folds select features on the training part of each split. Out-of-fold predictions determine the peak-score blend and diversity threshold. Each final fit reselects features from the complete training collection. All reported variants use five final seeds. The no-consensus variant removes the score-weighted C4′ similarity vote and retains candidate-pool normalization. Other candidate-set inputs include the relative potential scores.

The 11 geometry variables and six alternative topology blocks are available for CASP submissions. The auxiliary rsRNASP examples have CS-PPH, statistical-potential, physics and pool features. Missing entries become zero for screening and ridge regression. The tree estimators handle missing values internally. Consequently, comparisons across representations also reflect the availability of auxiliary features.

The C4′ similarity matrix is distinct from the experimental quality labels. For each pair in ascending submission-ID order, the first model supplies a 30 Å neighborhood and the second provides comparison distances. Agreement uses 1, 2, 4 and 6 Å tolerances. The resulting value fills both matrix entries. The coordinate stride is the larger of one and the integer part of the matched residue count divided by 220.

Correlations and AUC use `score_corr`. Top-1 uses `score_peak`. Top-5 and Top-10 for consensus variants also use the selected diversity threshold. Success at k requires at least one of the five highest-quality models among the first k. The statistics script reports each score separately on all four primary metrics in `score_heads.csv`. It computes 95% intervals for mean absolute within-target Spearman correlation by resampling released target IDs 10,000 times.

## Matched representations and sequence screening

To summarize deposited predictions without training, run the following commands from the repository root.

```sh
python experiments/rna/matched_statistics.py results/rna --out work/rna/matched
python experiments/rna/sensitivity.py --out work/rna/sensitivity
```

To repeat the fits on a compute node, use the work directory from the two-edition refit. The matched experiment uses CASP training examples for every representation. It evaluates the edge and common-witness H₁ descriptors separately and together, the full CS-PPH descriptor set, and six alternative representations. Each edition argument names the **test** set.

```sh
out="$CSW_WORK/rna/results"
python experiments/rna/paired_ranking.py --predictions "$out" --out "$out"
python experiments/rna/matched_descriptors.py CASP16 --workers 2
python experiments/rna/matched_descriptors.py CASP15 --workers 2
python experiments/rna/matched_statistics.py "$out"
RNA_WORKERS=2 python experiments/rna/sequence_screen.py
python experiments/rna/sensitivity.py --input "$out" --out "$out"
```

The sequence screen drops R1138, R1149 and R1156 from CASP15 training. All 6,680 CASP16 submissions stay in the test set. The edge and common-witness fits use the remaining 1,220 CASP15 examples and save predictions for each of five seeds. The full and no-consensus models also use the 1,502 auxiliary decoys. The refit writes to `$out/sequence_screen/`. The sensitivity script separately compares the primary fit with RNArank on the 15 CASP16 targets with a score for every candidate (2,522 models).

## Recompute physics and C4′ similarity from PDB files

The `rna_features.py` step above reuses complete caches without accessing raw coordinates. It checks 9,805 structure IDs and pool assignments, 17 physics columns, 89 similarity matrices with ordered IDs, and three finite energy scores for each of 1,502 decoys. The files are `rna_physics_all.parquet`, `rna_pool_lddt_matrices.pkl` and `decoy_potentials.parquet` under `$CSW_WORK/rna/`. If either physics file is absent, the script recomputes both. Missing decoy energies trigger rescoring. An inconsistent cache raises an error. Explicit rebuild options replace the corresponding files in the work directory.

For a coordinate rebuild, first unpack the input archive as above. Place the [RNArank benchmark](https://yanglab.qd.sdu.edu.cn/RNArank/benchmark/) archives in `$CSW_DATA/rna/` and extract the [rsRNASP training set](https://github.com/Tan-group/rsRNASP) so its directory is `$CSW_DATA/rna/rsrnasp_training_decoys/Training_decoy_set/`. The following example uses the repository's default public data directory.

```sh
export CSW_DATA="$PWD/public_data"
tar -xzf "$CSW_DATA/rna/CASP15_data.tar.gz" -C "$CSW_DATA/rna" CASP15_decoy
tar -xzf "$CSW_DATA/rna/CASP16_data.tar.gz" -C "$CSW_DATA/rna" CASP16_decoy
NPROC=4 python experiments/rna/rna_features.py --rebuild-physics
```

| Source | Models | Example path relative to `$CSW_DATA/rna/` |
|---|---:|---|
| CASP15 | 1,623 | `CASP15_decoy/R1116/R1116TS110_1.pdb` |
| CASP16 | 6,680 | `CASP16_decoy/R0254/R0254TS189_4.pdb` |
| rsRNASP | 1,502 | `rsrnasp_training_decoys/Training_decoy_set/3D2V/3dRNA-3D2V-1.pdb` |

The script resolves submissions from `base_tables/model_level_tables/rna_candidate_manifest.csv` and auxiliary IDs from `rsrnasp_decoy_labels.csv`, both under `$CSW_WORK/rna/`. It strips the target prefix and first underscore from each auxiliary ID to obtain the file stem. Missing or unreadable PDBs stop extraction before replacement. The physics step uses C4′ coordinates with phosphate fallback, and reads no reference structures. The benchmark labels, statistical potentials for CASP submissions and topology tables remain those in the input archive.

Optional auxiliary rescoring uses `NPROC=4 python experiments/rna/rna_features.py --rebuild-potentials`. On Linux install the executables and their parameter files under `$CSW_WORK/rna/base_tables/non_topology_baselines/src/`. The expected executable paths relative to this directory are `DFIRE-RNA/bin/DFIRE_RNA`, `rsRNASP/rsRNASP` and `cgRNASP/cgRNASP/cgRNASP` (three-bead model). This step uses only the rsRNASP decoy coordinates when both physics files are present.

## Independent RNArank predictions

`results/rna/rnarank_scores.csv` retains a row for every model in CASP16, with blank predictions for missing, invalid or conflicting records. Use `python experiments/rna/sensitivity.py --out work/rna` to recompute complete-pool metrics. Of 6,680 model IDs, 4,358 had usable residue-level files and 15 complete targets accounted for 2,522 models. Pool membership is determined before calculating performance. The three-decimal global score in the prediction file is used as written. Tied leaders receive their average observed quality. The published full-edition scores remain separate.

To read another set of weight-based predictions, use `python experiments/rna/read_rnarank.py BASE OUTPUT.csv`. BASE contains `CASP16_models.txt` with relative PDB paths and a directory `rnarank_predictions_16` of successful prediction files ending in `_plDDT.txt`. Exclude failed runs when collecting predictions. Optional trailing arguments are absolute paths to directories of failed batches to skip. Each residue index must be consecutive, with one result for each ATOM residue. The archived run used Rosetta name aliases and shared the energy-map lookup across energy channels. The accompanying scores allow evaluation without installing PyRosetta or obtaining external weights.

## Filtering rule and model quality

Run `python experiments/rna/filtration_sensitivity.py --out work/rna/filtration` from the repository root. This reads the deposited CASP-only predictions for the two 17-variable H₁ representations. It uses every candidate in each target pool and makes no new fits.

### Ranking contrasts

`h1_targets.csv` gives common-witness minus edge-based scores within each target. The primary contrast uses the absolute Spearman correlation of each prediction with local lDDT. Signed Spearman and Kendall τ-b retain the ordering direction. `h1_sensitivity.csv` reports target means and paired differences (`mean`), their signs across targets and 95% percentile intervals from 10,000 whole-group draws. The `equal_group` columns first average differences within each group and give those averages equal weight. `h1_omit_group.csv` removes each group in turn and recomputes the target mean difference.

The full test sets contain 12 CASP15 and 42 CASP16 targets. The cross-edition sensitivity excludes R1138, R1149 and R1156 when evaluating CASP15 and R1255, R1256, R1281 and R0281 when evaluating CASP16. These IDs come from the archived reference sequence matches and their CASP stage aliases. The singleton sensitivity excludes every group with multiple released IDs, using the grouping in `target_ranking.csv`. The intersection of these two subsets is also reported. All subsets retain the original predictions and training folds.

### Exploratory associations within targets

`h1_persistence_targets.csv` relates geometric quantities directly to local lDDT across models of the same target. `h1_persistence_summary.csv` reports signed associations averaged across targets and across groups, with the same group resampling. The source is `results/filtration/rna.parquet`. For each model, let Δ be common-witness minus edge-based total finite persistence, and F the count of finite intervals, including zero-duration intervals. Both filtrations have the same F in all 8,303 models. Δ/F is the difference between two mean finite lifetimes. It does not require matching individual bars.

| Measure | Definition |
|---|---|
| `extra`, `extra_per_nt` | Δ and Δ per nucleotide. Nucleotide count is constant within each target here. |
| `extra_per_finite`, `extra_per_cycle` | Δ divided by F or by the total number of intervals including unbounded intervals. |
| `extra_over_edge` | Δ divided by edge-based total finite persistence. Ten CASP15 models have zero denominator and are omitted from this ratio alone. |
| `finite_per_nt`, `edge_per_nt`, `common_per_nt` | F, edge-based persistence and common-witness persistence, each per nucleotide. |
| `adjust_finite`, `adjust_edge`, `adjust_finite_edge` | Partial Spearman correlations of Δ with lDDT. Regress their ranks separately on the ranks of F, edge-based persistence or both, with an intercept, then correlate the residuals. Kendall τ-b is left blank for these rows. |

Higher lDDT accompanies both more finite intervals per nucleotide and less additional lifetime per finite interval on 10 of 12 CASP15 targets and 34 of 42 CASP16 targets. These two quantities share F. Adjusting for F and edge-based persistence attenuates the mean rank association of Δ with lDDT. The individual quantities describe the observed geometry and the 17-variable comparison evaluates ranking performance.
