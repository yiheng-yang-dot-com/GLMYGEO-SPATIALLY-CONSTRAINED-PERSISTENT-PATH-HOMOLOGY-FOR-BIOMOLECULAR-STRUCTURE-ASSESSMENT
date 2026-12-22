"""Paired protein–DNA comparisons on the released 47 × 2 pose pools.

Replay from the archived ranks by default. To build the rank table after
refitting, pass --work with the docking work directory and --output with
an empty destination for the generated tables.
"""

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[2] / "results/docking"
IDS = ["target", "mode", "structure_id"]
MODES = ("bound", "unbound")
CUTOFFS = (1, 5, 10)
FEATURES = (
    "physics",
    "conventional",
    "edge",
    "edge_plus_witness_h1",
    "edge_plus_witness_curves",
    "descriptors",
)
TOPOLOGY = ("rips", "cech", "alpha", "dowker", "radial_lower_star", "ordinary_glmy")
PROCEDURES = {
    "CS-PPH Only (No Trad/Phys)": "descriptor_vote",
    "Pairwise Filtration Only (No CW)": "edge_vote",
    "Traditional + Physics Only (No CS-PPH)": "conventional_reference",
    **{f"Topo+{name}_Alone": f"topo_{name}" for name in TOPOLOGY},
}
PAIRS = (
    ("full", "ftdmp"),
    ("descriptor_vote", "conventional_reference"),
    ("descriptor_vote", "edge_vote"),
    ("descriptor_vote", "ftdmp"),
    ("full", "conventional_reference"),
    ("descriptors", "physics"),
    ("descriptors", "conventional"),
    ("descriptors", "edge"),
    ("edge_plus_witness_h1", "edge"),
    ("edge_plus_witness_curves", "edge"),
    ("edge", "conventional"),
    ("descriptors", "ftdmp"),
    ("descriptor_vote", "descriptors"),
    ("edge_vote", "edge"),
    *(("descriptors", f"topo_{name}") for name in TOPOLOGY),
)


def unique_pool(frame, name):
    if len(frame) != 18800 or not frame.structure_id.is_unique:
        raise ValueError(f"Expected 18,800 unique structures in {name}")
    pools = frame.groupby(["target", "mode"]).size()
    if set(frame["mode"]) != set(MODES) or frame.target.nunique() != 47:
        raise ValueError(f"Incomplete conditions or targets in {name}")
    if len(pools) != 94 or not pools.eq(200).all():
        raise ValueError(f"Expected 94 complete pools in {name}")


def read_folds(folder):
    files = sorted(folder.glob("*.parquet"))
    if len(files) != 47:
        raise ValueError(f"Expected 47 individual target files in {folder}")
    return pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)


def merge_scores(base, scores, name):
    unique_pool(scores, name)
    if "label_ligand_rmsd" in scores:
        truth = scores.set_index("structure_id").label_ligand_rmsd
        if not np.allclose(truth.loc[base.structure_id], base.label_ligand_rmsd, atol=1e-4, rtol=0):
            raise ValueError(f"RMSD label mismatch in {name}")
    return base.merge(scores[IDS + [name]], on=IDS, how="left", validate="one_to_one", sort=False)


def build_archive(work, output):
    """Store the exact ranking as well as scores to disambiguate equal values."""
    base = pd.read_csv(work / "results/predictions.csv")
    unique_pool(base, "predictions")
    original = read_folds(work / "abl_folds")
    for variant, name in PROCEDURES.items():
        part = original.loc[original.variant == variant].rename(columns={"score": name})
        base = merge_scores(base, part, name)
    matched = read_folds(work / "matched_folds")
    unique_pool(matched, "feature sets")
    selected = [c for c in matched if c.endswith(("_features", "_added"))]
    if matched.groupby(["mode", "target"])[selected].nunique().ne(1).any().any():
        raise ValueError("Feature counts vary within a pool")
    counts = matched.groupby(["mode", "target"])[selected].first()
    counts.to_csv(output / "screening_counts.csv")
    for name in FEATURES:
        base = merge_scores(base, matched, name)
    if not np.array_equal(base.conventional.to_numpy(), base.conventional_reference.to_numpy()):
        raise ValueError("The two fits using the same conventional inputs disagree")
    names = [*PROCEDURES.values(), *FEATURES]
    if not np.isfinite(base[names].to_numpy()).all():
        raise ValueError("Missing or nonfinite scores")
    ranks = base[IDS].copy()
    for name in names:
        # Preserve the original NumPy 1.24.3 quicksort tie resolution.
        order = np.zeros(len(base), dtype=np.int16)
        for _, group in base.groupby(["mode", "target"]):
            indices = np.argsort(-group[name].to_numpy(), kind="quicksort")
            order[group.index.to_numpy()[indices]] = np.arange(1, 201)
        ranks[name] = base[name]
        ranks[name + "_rank"] = order
    ranks.to_parquet(output / "comparison_ranks.parquet", index=False)


def first_hits(predictions, ranks):
    unique_pool(predictions, "predictions")
    unique_pool(ranks, "comparison ranks")
    combined = predictions.merge(ranks, on=IDS, validate="one_to_one", sort=False)
    unique_pool(combined, "combined")
    rows = []
    names = ["full", "ftdmp", *PROCEDURES.values(), *FEATURES]
    for (mode, target), g in combined.groupby(["mode", "target"]):
        ok = g.label_ligand_rmsd.to_numpy() <= 10.0
        for method in names:
            rank = g["final_rank" if method == "full" else method + "_rank"].to_numpy()
            if not np.array_equal(np.sort(rank), np.arange(1, 201)):
                raise ValueError(f"Invalid order for {mode} {target} {method}")
            hit = rank[ok].min() if ok.any() else 201
            early = late = hit
            if method not in ("full", "ftdmp"):
                s = g[method].to_numpy()
                if not np.isfinite(s).all() or (np.diff(s[np.argsort(rank)]) > 0).any():
                    raise ValueError(f"Score and rank disagree for {method}")
                if ok.any():
                    best = s[ok].max()
                    early = int((s > best).sum()) + 1
                    late = early + int(((s == best) & ~ok).sum())
            rows.append((mode, target, method, hit, early, late))
    return pd.DataFrame(
        rows, columns=["mode", "target", "method", "first", "first_best_tie", "first_worst_tie"]
    )


def exact_p(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def holm(p_values):
    """Adjust a family of exact p values and return them in input order."""
    ordered = p_values.sort_values()
    products = ordered.to_numpy() * np.arange(len(ordered), 0, -1)
    return pd.Series(np.maximum.accumulate(products).clip(max=1.0), index=ordered.index).reindex(
        p_values.index
    )


def statistics(first):
    rng = np.random.default_rng(301)
    draws = np.empty((50000, 47), dtype=np.uint8)
    for start in range(0, len(draws), 500):
        block = draws[start : start + 500]
        block[:] = rng.integers(0, 47, size=block.shape)
    comparisons = []
    summary = []
    for mode, group in first.groupby("mode"):
        pivot = group.pivot(index="target", columns="method", values="first")
        for cutoff in CUTOFFS:
            for method, part in group.groupby("method"):
                summary.append(
                    (
                        mode,
                        cutoff,
                        method,
                        int((part["first"] <= cutoff).sum()),
                        int((part.first_worst_tie <= cutoff).sum()),
                        int((part.first_best_tie <= cutoff).sum()),
                    )
                )
            success = (pivot <= cutoff).astype(int)
            for a, b in PAIRS:
                x, y = success[a], success[b]
                diff = (x - y).to_numpy(dtype=np.int8)
                wins, losses = int((diff == 1).sum()), int((diff == -1).sum())
                both = int((x & y).sum())
                samples = diff[draws].mean(axis=1)
                lo, hi = np.quantile(samples, [0.025, 0.975])
                comparisons.append(
                    (
                        mode,
                        cutoff,
                        a,
                        b,
                        int(x.sum()),
                        int(y.sum()),
                        both,
                        wins,
                        losses,
                        47 - both - wins - losses,
                        wins - losses,
                        diff.mean(),
                        lo,
                        hi,
                        exact_p(wins, losses),
                    )
                )
    pairs = pd.DataFrame(
        comparisons,
        columns=[
            "mode",
            "top_k",
            "method",
            "comparator",
            "hits",
            "comparator_hits",
            "both",
            "method_only",
            "comparator_only",
            "neither",
            "gain",
            "fraction_difference",
            "ci_lower",
            "ci_upper",
            "p_exact",
        ],
    )
    # Each method pair comprises six endpoints, three ranks for each condition.
    pairs["p_holm_six"] = pairs.groupby(["method", "comparator"])["p_exact"].transform(holm)
    pairs["p_holm_all"] = holm(pairs.p_exact)
    totals = pd.DataFrame(
        summary, columns=["mode", "top_k", "method", "hits", "tie_minimum", "tie_maximum"]
    )
    return pairs, totals


def comparison_table(first):
    """Keep published counts separate from ranks evaluated on the common pools."""
    published = pd.read_csv(RESULTS.parents[1] / "data/docking/published.csv")
    names = {
        "ftdmp": "FTDMP (official ranking of the released poses)",
        "full": "GLMYgeo (composite)",
        "descriptors": "GLMYgeo (direct descriptors)",
        "edge": "Edge model (direct)",
        "conventional": "Conventional and physical (direct)",
    }
    rows = []
    for mode in MODES:
        mode_data = first.loc[first["mode"] == mode]
        rows.extend(published[published["mode"] == mode].to_dict("records"))
        for key, method in names.items():
            ranks = mode_data.loc[mode_data.method == key, "first"]
            hits = {f"Top{k}": int((ranks <= k).sum()) for k in CUTOFFS}
            rows.append(
                {
                    "mode": mode,
                    "method": method,
                    **hits,
                    "source": "FTDMP release" if key == "ftdmp" else "this work",
                }
            )
        available = mode_data.loc[mode_data.method == "ftdmp", "first"].le(200).sum()
        rows.append(
            {
                "mode": mode,
                "method": "Acceptable pose available",
                **{f"Top{k}": int(available) for k in CUTOFFS},
                "source": "FTDMP release",
            }
        )
    return pd.DataFrame(rows, columns=published.columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.work and not args.output:
        parser.error("Use --output to store results from new fits")
    source = RESULTS
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    if args.work:
        build_archive(args.work, args.output)
        source = args.output
    data = args.work / "results" if args.work else RESULTS
    first = first_hits(
        pd.read_csv(data / "predictions.csv"), pd.read_parquet(source / "comparison_ranks.parquet")
    )
    pairs, summary = statistics(first)
    tables = {
        "main_comparison.csv": comparison_table(first),
        "first_hits.csv": first.replace(201, np.nan),
        "paired_effects.csv": pairs,
        "tie_sensitivity.csv": summary,
    }
    for filename, table in tables.items():
        if args.output:
            table.to_csv(args.output / filename, index=False, float_format="%.10g")
        else:
            archived = pd.read_csv(source / filename)
            pd.testing.assert_frame_equal(
                archived, table, check_dtype=False, check_exact=False, atol=1e-9, rtol=1e-9
            )
    print(summary.loc[summary.top_k == 10].to_string(index=False))


if __name__ == "__main__":
    main()
