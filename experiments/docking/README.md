# Protein–DNA pose ranking

Each of the 47 [benchmark targets](https://doi.org/10.1093/nar/gkn386) has 200 relaxed poses in each condition in the [FTDMP release](https://doi.org/10.5281/zenodo.12804208). Bound and unbound forms stay in the same outer fold. We use the [FTDMP](https://doi.org/10.1002/prot.26792) order of the released poses for paired comparisons. The published HDOCK and pyDockDNA values in [published.csv](../../data/docking/published.csv) are quoted from that paper.

## Reproduce the rankings

Run `python reproduce.py docking` from the repository root to check all 94 pose lists and write paired and sensitivity analyses to `work/replay/docking/`. Table 3 uses `descriptors_rank` in `comparison_ranks.parquet` for direct scoring and `final_rank` in `predictions.csv` for composite scoring.

## Refit on Linux

Install [Git LFS](https://git-lfs.com/) and the [Python dependencies](../../README.md). Work in a Git clone with a fresh output directory. The LFS file is required only for refitting. The archive supplies the feature table and target maps in `docking/data/`, descriptors and contact tables in `docking/inputs/`, and interaction scores and similarity matrices in `docking/pools/`. The three training scripts use Linux fork workers to share the input tables.

```sh
git lfs pull --include="results/docking/inputs/Protein_DNA_ranking_inputs.tar.gz"
export CSW_WORK="$PWD/work"
unset CSW_CORRECTIONS CSW_REUSE_CONTROLS TARGET_START TARGET_STOP
mkdir -p "$CSW_WORK"
tar -xzf results/docking/inputs/Protein_DNA_ranking_inputs.tar.gz -C "$CSW_WORK"
python experiments/docking/docking_ranker.py
python experiments/docking/docking_ablations.py 0 47
python experiments/docking/matched_features.py 0 47
python experiments/docking/docking_statistics.py
python experiments/docking/paired_docking.py --work "$CSW_WORK/docking" --output "$CSW_WORK/docking/paired"
```

After extraction, the first three Python commands can run concurrently if memory permits. Each worker uses four LightGBM threads. Set `NPROC` to control the number of workers. To distribute targets, set `TARGET_START` and `TARGET_STOP` for the ranker and pass the same indices to the other two fits. Use disjoint half-open ranges in sorted target order. Run the final two commands in sequence after all 47 folds finish.

The ranker writes one selection record per fold in `$CSW_WORK/docking/results`. The statistics script checks them and creates `selection_folds.json`, the consolidated record used for replay. The fixed-budget comparison and feature scripts write independent folds to `abl_folds/` and `matched_folds/`. The final command uses both to produce the tables in `paired/`.

## Training labels and consensus

Both direct and composite models use the released ligand RMSD and [CAD-score](https://doi.org/10.1002/prot.24172) labels. The regression target is `-log(max(RMSD, 0.3)) + 2.5 * CAD`, with missing CAD values set to zero. These labels enter the fit on training targets only. The composite method also uses a similarity vote related to [VoroIF-jury](https://doi.org/10.1002/prot.26569). The local implementation in [docking_ranker.py](docking_ranker.py) combines the maximum support and the mean of the three strongest support values with weights 0.55 and 0.45.

## Nested ranking

Each inner training split selects up to 180 condition-specific and 120 pooled features, retaining up to 240 after removing overlap. Per-target association vectors are computed once. Selection sums the vectors for the current training targets only. The same five grouped validation folds determine which training scope and consensus parameters to use. The resulting inner predictions also select a diversity radius from 0, 2.5, 4, 5.5, 7.5, 10 and 13 Å by maximizing Top-10 hits plus half the Top-5 hits. Ties favor the smaller radius. The outer score and the saved radius determine the final ranking.

Prediction heads comprise a 10 Å classifier, a relevance ranker and a joint RMSD/CAD regression. A 6 Å classifier requires at least 20 positive training poses. The unbound collection contains 17 such poses, so its condition-specific model uses three heads. The pooled model uses four. Blending averages percentiles of the heads shared by both models. Each final model uses five seeds for a single training scope or three seeds per scope in the blend.

The full score, the unmodified consensus order and the score without the consensus vote use the same fitted heads. Separate fixed-budget procedures use up to 160 features and two seeds. They compare entire scoring procedures. The statistics script stores the final rank, per-target first success, curves and unadjusted two-sided exact McNemar results. A blank first-success rank indicates that none of the 200 poses met the 10 Å ligand RMSD criterion.

## Shared-pool comparisons

The nested ranker selects the training scope, voting rule and diversity radius. A separate feature comparison fixes the ranking rule. Each fold excludes both forms of the held-out target before selecting features. Bound fits use the other 46 bound pools and unbound fits use the other 92 pools. All six feature sets use the same four prediction heads, seeds 0 and 1, an upper limit of 160 columns and the mean of within-pool percentile scores. We omit contact voting and diversification for these fits. The six independent topology models use this same fixed rule.

| Column name | Inputs or procedure |
| --- | --- |
| full | Complete nested model with its selected vote and diversity settings |
| ftdmp | Official ranking of these poses |
| descriptor_vote | Descriptor features and the fixed witness-contact vote, including the configured physical vote inputs for bound partners |
| edge_vote | Edge filtration and pair-contact vote with conventional terms |
| conventional_reference | Original conventional comparison scores |
| physics | 61 physical, contact and pose-neighborhood variables, excluding witness terms |
| conventional | Physical terms and conventional patch, path count, geometry and chemistry descriptors (2,759 candidates) |
| edge | Conventional features, edge filtration and pair-contact statistics (2,829 candidates) |
| edge_plus_witness_h1 | Edge inputs plus four common-witness first-homology summaries in raw, standardized and percentile form (2,841 candidates) |
| edge_plus_witness_curves | Previous row plus interval count curves and differences between the two filtrations (2,925 candidates) |
| descriptors | Path, witness and contact descriptors without the vote (4,890 candidates) |
| topo_* | Separate fits for Vietoris–Rips, Čech, alpha, Dowker, radial lower-star and ordinary GLMY features |

At ten unbound poses, `descriptors` recovers 15 targets, including all 6 recovered by FTDMP, all 8 by `conventional`, and all 10 by `edge`. For bound partners the corresponding counts are 39, 42, 42 and 42. The 15 recoveries concern the full descriptor set. Adding first-homology summaries or curves to the edge inputs yields 9 and 10 recoveries, respectively.

## Reading the results

The per-pose table `comparison_ranks.parquet` stores fixed-budget scores and their integer ranks. The training run used NumPy 1.24.3 quicksort. Other versions can resolve ties differently. The primary and official ranks are in `predictions.csv`. The number of selected inputs and the number drawn from the additional features appear in `screening_counts.csv`. Expanding the input pool can change which columns pass screening.

The deposited feature table contains the same 49 filtration fields as the training inputs for every one of the 18,800 pose IDs. The two independent runs of the conventional comparison give identical scores and pose orders. The six topology models reproduce all 36 Top-1, Top-5 and Top-10 counts in `topology_controls.csv`.

The `first_hits.csv` table uses a blank rank when none of the 200 poses has a ligand RMSD at or below 10 Å. The first possible and last possible ranks within tied scores bracket each observed first hit. The corresponding bounds on solved target counts appear in `tie_sensitivity.csv`. The full and official lists have fixed orders.

The `paired_effects.csv` table uses all 47 targets per condition. Its difference is the fraction solved by the named method minus that of its comparator. The 95% percentile intervals come from 50,000 joint resamples of targets with seed 301. The exact two-sided McNemar test conditions on discordant outcomes. `p_holm_six` adjusts for ranks 1, 5 and 10 under both conditions within a method pair. `p_holm_all` jointly adjusts for all 120 comparisons. These analyses describe variation across observed targets and exclude retraining uncertainty. Within each training fold the feature screen uses ordinal ranks with NumPy tie ordering.

## Shortlist sensitivity

All analyses retain the deposited rankings. For a new fit, run the following command after building the paired tables.

```sh
python experiments/docking/budget_sensitivity.py --work "$CSW_WORK/docking" --output "$CSW_WORK/docking/paired"
```

* `budget_sensitivity.csv` counts targets with a ligand RMSD at or below 10 Å among the first 1 through 20 poses. `rmsd_sensitivity.csv` holds the list length at 10 and varies the cutoff across 5, 7.5, 10 and 12.5 Å. `available` counts targets with any qualifying pose in the full pool of 200. All rates use 47 targets.
* In both tables, `gain` is the direct descriptor count minus the FTDMP count. Its minimum and maximum span all ways of resolving equal direct scores while keeping FTDMP fixed. These limits measure tie sensitivity. The nested list sizes share the same targets and rankings.
* `top10_rmsd.csv` records the lowest ligand RMSD in each ten-pose list, in Å. A positive `improvement` means that the direct list contains a closer pose than the FTDMP list. `descriptors_min` and `descriptors_max` are the extreme attainable errors when a tied block crosses the tenth slot. The most favorable order includes the lowest-error member of that block. The least favorable order fills the remaining slots with its highest-error members.
* `top10_rmsd_summary.csv` reports the median paired improvement across all 47 targets. The 95% percentile bootstrap uses 50,000 paired resamples and seed 301. The separate distribution-free median interval uses the 17th and 31st ordered differences, with nominal binomial coverage 96.0%. Both include zero differences. The exploratory two-sided sign test omits exact zero differences and uses equal probability for the two directions. Its unadjusted P value is separate from the binary comparisons.

For the unbound targets, direct ranking yields a lower minimum error in 37 cases, the same in two, and a higher minimum in eight. The paired median improvement is 3.018 Å. The corresponding bound counts are 4, 31 and 12. A small minimum error indicates that a shortlist contains a pose close to the experimental complex. Choosing that pose requires additional information.

`unbound_gains.csv` follows the nine unbound targets gained over FTDMP at 10 Å and ten poses. FTDMP first retrieves an acceptable pose at ranks 29–58. The specific pose recovered first by direct scoring has an FTDMP rank of 37–108. The fixed unbound vote mixes 40% direct score and 60% consensus percentile. The script recovers that percentile algebraically and checks it against the within-pool ranks of all 9,400 unbound poses. After voting, 1AZP moves from 6 to 11 and 2IRF from 8 to 14. For 1PT3 the tracked pose moves from 6 to 14, but another acceptable pose ranks third. This comparison isolates the fixed vote. The nested model also changes inputs and ranking rules.

## Unbound 1AZP coordinates

1AZP is alphabetically first among the nine additional unbound targets. The illustration shows the pose with the lowest published ligand RMSD in each ten-pose list. The [scene files](../../data/docking/1AZP/) include protein backbone atoms on chain A and the sugar–phosphate backbones of DNA chains B and C. The [pose table](../../data/docking/1AZP/poses.csv) records both rankings and the source IDs.

Extract `Protein-DNA.tar.gz` from the [FTDMP pose release](https://doi.org/10.5281/zenodo.12804208) into `$CSW_WORK`. To regenerate the coordinates, run

```sh
python experiments/docking/prepare_shortlist_scene.py "$CSW_WORK/Protein-DNA" --output "$CSW_WORK/1AZP"
```

The script checks all 200 IDs, official ranks and released ligand RMSDs in `Unbound_docking/1AZP`. It retains the FTDMP candidate frame, superposes the direct candidate on the 66 matched protein Cα atoms by a proper rigid transformation, and transfers that transformation unchanged to both DNA strands. This gives a protein Cα RMSD of 0.0344 Å between the two candidates. The ligand RMSDs of 9.408 and 31.079 Å come from `rmsd_results.txt` and refer to the experimental target in [the benchmark archive](https://doi.org/10.5281/zenodo.10517524), `dna-protein/1AZP/1AZP.pdb`. The scene contains the two predictions. Its display alignment does not recalculate the published ligand RMSDs.
