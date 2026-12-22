# Molecular filtration records

The three Parquet tables contain the 49 corrected first-homology fields,
keyed by the original structure identifier. They replace the corresponding
fields before candidate-pool normalization or feature selection. These
tables describe coordinates and contain no training labels or fitted scores.

| File stem | Structures | Source |
|---|---:|---|
| rna | 8,303 | CASP15 and CASP16 models |
| decoy | 1,502 | rsRNASP training decoys |
| pd | 18,800 | FTDMP bound and unbound docking candidates |

The supplied refit archives already contain these fields. Leave `CSW_CORRECTIONS`
unset for those archives. Only for earlier feature tables, set this variable
from the repository root before running the rankers.

```sh
export CSW_CORRECTIONS="$PWD/results/filtration"
```

The corresponding CSV files document the computation for each structure.
The separate `cache_coverage.csv` stratifies the original extraction records
by the witness-cloud nearest-neighbor implementation (dense distances or a
spatial tree), availability of the scope flag, selection truncation, and
presence of unbounded bars. A zero selection-truncation count refers to
the search within the retained contact sets. The geometric neighbor and
contact-alternative quotas still apply.
The zero-based index follows the original manifest. The neighbor count is
the upper limit used in graph construction. For a missing historical scope
flag, the full contact quota was checked against graph counts, vertex gaps
and the original summaries. The columns ending in `_added` give the number
of early boundary columns added for the pairwise (pw) and common-witness (cw)
filtrations. The columns ending in `_changed` indicate a change above
10⁻⁸ in at least one corresponding summary. The `_delta` fields give corrected
minus previous finite-interval total persistence in Å.

Two identifiers, R1285TS317_3 and R0285TS317_3, had inconsistent vertex
records. Their structure files differed only in the target header. The
ordered heavy atoms, metadata, coordinates and earlier feature values were
identical. One direct recalculation therefore supplied both rows. The
columns for extra cache columns and timings are blank for these two rows.
All other rows passed replay. Each identifier retains its original evaluation
unit.

`change_summary.csv` reports the distributions of within-structure changes
in finite total persistence. The contrast is common-witness minus pairwise
total persistence, with absolute differences of at most 10⁻⁸ Å treated as
unchanged. The contrast increased in 28,585 structures, stayed unchanged
in 19 and decreased in one. A correction can affect either filtration.
These counts measure changes in the descriptor, not predictive performance.

## Coordinate check

`molecular_check.csv` documents the independent reduction for 20 structures.
For each of CASP15, CASP16, rsRNASP, bound and unbound docking, take every
floor(N/34)-th model in manifest order starting from the first. Sort this
subset by the number of vertices with recorded gaps, breaking ties by model
ID. Select the smallest, median, 80th-percentile and largest entries, using
zero-based indices 0, floor(n/2), floor(4n/5) and n−1. The resulting graphs
have 87–2,499 vertices. Thirteen inputs lack a historical scope flag.

The fresh route recomputed 163,481 path births, including paths without a
triangle or parallel partner. For the 124,832 paths with a cached gap, the
maximum absolute difference was 3.28 × 10⁻¹³ Å. All 40 barcodes agreed within
10⁻⁸ Å, across 69,458 interval pairs including zero-duration and unbounded
intervals. Both routes use the same atom parser, contact graph and geometric
solver. The fresh calculation uses a separate reduction of raw path
boundaries. See the [implementation notes](../../experiments/features/README.md).
The reported elapsed times include parsing and graph construction on the
cache side; the fresh side reuses that graph.

## Targeted check of the single decrease

The CASP15 model R1126TS238_3 was checked separately after the cohort
analysis and is excluded from the size-stratified sample above. In
`contrast_check.csv`, 215 additional pairwise columns lowered finite total
persistence by 0.055522 Å. Twenty additional common-witness columns lowered
it by 0.181435 Å. The contrast therefore decreased by 0.125913 Å. Both
barcodes agreed with the fresh calculation, which recomputed 25,246 path
births. The maximum disagreement on 18,125 cached paths was 3.25 × 10⁻¹⁴ Å
or less.
