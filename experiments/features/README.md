# Recomputing first homology

For a new data set, use `compute_cspph_features.py`. The optional incremental
route below is for existing feature tables produced by the original contact
and witness pipeline. Both routes use the same early filling columns.

From the repository root on Linux, extract features for the included tRNA structure:

```sh
mkdir -p work
printf '3L0U\tdata/trna_3l0u/3L0U.pdb\n' > work/3l0u.tsv
python experiments/features/compute_cspph_features.py work/3l0u.tsv work/features all --workers 1
```

This writes `work/features/3L0U.parquet` and `work/features/per_vertex/3L0U.npz`.
Reruns skip structures with both outputs. If any structure fails, the command
exits with a nonzero status and keeps the successful outputs.

## Geometric inputs and algebra

The input manifest is a tab-separated file with no header, one structure ID
and coordinate path per line. The same structure parser, atom order, contact
limits and interface scope must be used for both runs. Use `pd` for the
protein–DNA interface and `all` for RNA. Use a fresh output directory.

For an ordered endpoint pair, sort its available two-step paths by birth.
Before the shortcut edge is present, the shortcut coefficients in a boundary
must sum to zero. Pair each later path with the earliest one. These differences
span the kernel at each scale, including ties. Once the shortcut is present,
individual triangle boundaries span the group. When the final graph has no
shortcut, the original generator list already contains all pairs. Compute the
anchors separately for edge births and common-witness births. Return paths
have a regular boundary consisting of the reciprocal edges.

The additional columns enter the global binary boundary reduction. Motif
counts and delays continue to describe the original final-graph triangles,
parallel-path pairs without a final shortcut and reciprocal pairs. The H1
grid columns count finite intervals on a half-open grid. The unpaired counts
are recorded separately. A full Betti curve includes unpaired births once
their birth scale is reached.

## Reuse of existing geometry

For each two-step path visited by the original extractor, one copy of the
gap is appended at each of its three vertices, in path visitation order.
The cache stores no path IDs. Replay that order, check all three copies,
and add the gap to the larger edge birth. Verify graph counts, exhaustion
of the gap lists and the original persistence summaries before applying
the correction. The checks cannot identify every possible permutation among
equal values. Recompute from coordinates if the extraction order or input
protocol changed. Include samples from every cache source in the independent
comparison described below.

Run from this directory. The following example uses one partition.

```sh
python update_persistence.py manifest.tsv existing_features parts --scope all --workers 4
python merge_updates.py manifest.tsv parts corrected_h1.parquet
```

For a parallel run, choose a common partition count P and invoke the first
command with `--parts P --part i` for each i from 0 through P−1. The source
range for part i is [floor(iN/P), floor((i+1)N/P)). The merge checks every
index and structure ID against the source. Retain the per-part audit CSVs.
For failed rows, run the original coordinate extractor with the corrected
core on a manifest containing just those IDs, using the original scope.
Pass the fresh output directory to `merge_updates.py` via `--recomputed`
and the original feature directory via `--original` to recover the changes
in total persistence for those rows.
If the graph or unrelated input features also changed, use the entire fresh
feature record for the structure and investigate the input discrepancy.

The output contains the structure ID and 49 H1 fields. Replace the matching
columns in the original data by ID before computing relative features or
performing feature selection. Preserve column order and use separate
candidate pools for each target and docking condition.

## Independent comparison

Prepare a tab-separated file without a header containing the dataset name,
structure ID, coordinate path, original feature directory and scope. Run
`python verify_increment.py sample.tsv comparison.csv --workers 4`.
This recomputes geometric support from atom coordinates for every two-step
path, including those without a final triangle or a parallel partner. It
reduces the raw boundaries in the ambient ordered-pair space over F2,
ordering missing edges last. The rows of inactive edges must cancel. For a
finite pivot the death is the larger of path time and pivot-edge time.
Compare all sorted birth/death pairs, including infinite intervals, and
the individual recovered support times with an absolute tolerance of
10⁻⁸ Å. The two routes share graph construction and the support solver.
