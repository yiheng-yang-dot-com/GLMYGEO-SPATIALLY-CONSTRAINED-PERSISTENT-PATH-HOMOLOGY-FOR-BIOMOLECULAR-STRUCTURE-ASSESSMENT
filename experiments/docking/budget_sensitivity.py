"""Replay the docking rankings across list sizes and ligand RMSD tolerances.

Run without arguments to check the deposited tables. Use --output to write
the tables, optionally adding --work for a newly fitted docking directory.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paired_docking import IDS, MODES, RESULTS, TOPOLOGY, exact_p, first_hits


TOP_K = 10
CUTOFF = 10.0
TOLERANCES = (5.0, 7.5, CUTOFF, 12.5)
METHODS = (
    "descriptors",
    "ftdmp",
    "descriptor_vote",
    "full",
    "edge",
    "conventional",
    "physics",
    "edge_vote",
    "edge_plus_witness_h1",
    "edge_plus_witness_curves",
    *(f"topo_{name}" for name in TOPOLOGY),
)
ERROR = "label_ligand_rmsd"


def rank_field(method):
    return "final_rank" if method == "full" else f"{method}_rank"


def direct_tie_bounds(pool):
    """Extremes of the smallest RMSD achievable in ten slots at a tied boundary."""
    boundary = pool.loc[pool.descriptors_rank == TOP_K, "descriptors"].item()
    fixed = pool.loc[pool.descriptors > boundary, ERROR]
    tied = pool.loc[pool.descriptors == boundary, ERROR]
    remaining = TOP_K - len(fixed)
    # The least favorable order fills every available slot with the largest errors.
    lowest = min(tied.min(), fixed.min())
    highest = min(tied.nlargest(remaining).min(), fixed.min())
    return lowest, highest


def top10_errors(poses):
    rows = []
    for (mode, target), group in poses.groupby(["mode", "target"]):
        scores = {
            method: group.loc[group[rank_field(method)] <= TOP_K, ERROR].min() for method in METHODS
        }
        lower, upper = direct_tie_bounds(group)
        if not lower <= scores["descriptors"] <= upper:
            raise ValueError(f"Invalid tie limits for {mode}/{target}")
        rows.append(
            {
                "mode": mode,
                "target": target,
                "pool_best": group[ERROR].min(),
                **scores,
                "descriptors_min": lower,
                "descriptors_max": upper,
                "improvement": scores["ftdmp"] - scores["descriptors"],
            }
        )
    return pd.DataFrame(rows)


def counts(mode, k, tolerance, success):
    """One paired outcome per target, with the official order always fixed."""
    direct, official = success.descriptors, success.ftdmp
    totals = success.sum().astype(int).to_dict()
    return {
        "mode": mode,
        "top_k": k,
        "rmsd_cutoff": tolerance,
        "n_targets": len(success),
        **totals,
        "gain": totals["descriptors"] - totals["ftdmp"],
        "gain_min": totals["descriptors_min"] - totals["ftdmp"],
        "gain_max": totals["descriptors_max"] - totals["ftdmp"],
        "both": int((direct & official).sum()),
        "descriptors_only": int((direct & ~official).sum()),
        "ftdmp_only": int((official & ~direct).sum()),
        "neither": int((~direct & ~official).sum()),
    }


def sensitivity(first, errors):
    budget, limits = [], []
    for mode in MODES:
        rows = first.loc[first["mode"] == mode]
        first_rank = rows.pivot(index="target", columns="method", values="first")
        first_rank = first_rank[list(METHODS)].copy()
        direct = rows.loc[rows.method == "descriptors"].set_index("target")
        first_rank["descriptors_min"] = direct.first_worst_tie
        first_rank["descriptors_max"] = direct.first_best_tie
        available = first_rank.ftdmp.le(200)
        for k in range(1, 21):
            success = first_rank.le(k)
            success.insert(0, "available", available)
            budget.append(counts(mode, k, CUTOFF, success))

        minima = errors.loc[errors["mode"] == mode].set_index("target")
        for tolerance in TOLERANCES:
            success = minima[list(METHODS)].le(tolerance)
            success.insert(0, "available", minima.pool_best <= tolerance)
            success["descriptors_min"] = minima.descriptors_max <= tolerance
            success["descriptors_max"] = minima.descriptors_min <= tolerance
            if tolerance == CUTOFF:
                # Cross-check target identities, including ties, at the common endpoint.
                expected = first_rank.le(TOP_K)
                expected.insert(0, "available", available)
                pd.testing.assert_frame_equal(success, expected, check_names=False)
            limits.append(counts(mode, TOP_K, tolerance, success))
    return pd.DataFrame(budget), pd.DataFrame(limits)


def paired_summary(errors):
    """Positive differences indicate lower minimum ligand RMSD with direct scoring."""
    rows = []
    for mode, group in errors.groupby("mode"):
        n = len(group)
        # Invert the two-sided binomial test to get an order-statistic interval
        # for the population median, retaining the zero differences.
        index = max(j for j in range(n // 2) if exact_p(j, n - j) <= 0.05)
        for order, column in (
            ("archived", "descriptors"),
            ("least_favorable", "descriptors_max"),
            ("most_favorable", "descriptors_min"),
        ):
            d = (group.ftdmp - group[column]).to_numpy()
            lower, higher = int((d > 0).sum()), int((d < 0).sum())
            ordered = np.sort(d)
            rng = np.random.default_rng(301)
            bootstrap = np.concatenate(
                [np.median(d[rng.integers(0, n, size=(500, n))], axis=1) for _ in range(100)]
            )
            lo, hi = np.quantile(bootstrap, [0.025, 0.975])
            rows.append(
                {
                    "mode": mode,
                    "tie_order": order,
                    "n_targets": n,
                    "direct_lower": lower,
                    "equal": n - lower - higher,
                    "direct_higher": higher,
                    "direct_median": group[column].median(),
                    "ftdmp_median": group.ftdmp.median(),
                    "paired_median_improvement": np.median(d),
                    "bootstrap_lower": lo,
                    "bootstrap_upper": hi,
                    "median_lower": ordered[index],
                    "median_upper": ordered[-index - 1],
                    "binomial_coverage": 1 - exact_p(index, n - index),
                    "p_sign": exact_p(lower, higher),
                }
            )
    return pd.DataFrame(rows)


def unbound_gains(poses, errors):
    """Track the very same first acceptable direct pose through both other orders."""
    gains = errors.loc[
        (errors["mode"] == "unbound") & (errors.descriptors <= CUTOFF) & (errors.ftdmp > CUTOFF)
    ]
    unbound = poses.loc[poses["mode"] == "unbound"].copy()
    # The fixed unbound vote combines 40% direct score with 60% consensus percentile.
    recovered = (unbound.descriptor_vote - 0.40 * unbound.descriptors) / 0.60
    ranks = recovered.round(10).groupby(unbound.target).rank(pct=True)
    np.testing.assert_allclose(ranks, recovered, rtol=0, atol=1e-10)
    unbound["consensus_percentile"] = ranks
    records = []
    for row in gains.itertuples():
        group = unbound.loc[unbound.target == row.target]
        acceptable = group.loc[group[ERROR] <= CUTOFF]
        pose = acceptable.loc[acceptable.descriptors_rank.idxmin()]
        overtook = group.loc[
            (group.descriptors_rank > pose.descriptors_rank)
            & (group.descriptor_vote_rank < pose.descriptor_vote_rank)
        ]
        vote_rank = int(acceptable.descriptor_vote_rank.min())
        records.append(
            {
                "target": row.target,
                "structure_id": pose.structure_id,
                "descriptors_first": int(pose.descriptors_rank),
                "ftdmp_first": int(acceptable.ftdmp_rank.min()),
                "vote_first": vote_rank,
                "ftdmp_same_pose": int(pose.ftdmp_rank),
                "vote_same_pose": int(pose.descriptor_vote_rank),
                "ligand_rmsd": pose[ERROR],
                "cad_score": pose.label_cadscore,
                "direct_score": pose.descriptors,
                "consensus_percentile": pose.consensus_percentile,
                "voted_score": pose.descriptor_vote,
                "overtaking_poses": len(overtook),
                "overtaking_above_cutoff": int((overtook[ERROR] > CUTOFF).sum()),
                "lost_after_vote": int(vote_rank > TOP_K),
                "descriptors_best10": row.descriptors,
                "ftdmp_best10": row.ftdmp,
                "vote_best10": row.descriptor_vote,
                "acceptable_in_pool": len(acceptable),
            }
        )
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.work and not args.output:
        parser.error("Specify --output for newly fitted results")
    data = args.work / "results" if args.work else RESULTS
    paired = args.work / "paired" if args.work else RESULTS
    predictions = pd.read_csv(data / "predictions.csv")
    ranks = pd.read_parquet(paired / "comparison_ranks.parquet")
    first = pd.read_csv(paired / "first_hits.csv")
    replay = first_hits(predictions, ranks).replace(201, np.nan)
    pd.testing.assert_frame_equal(first, replay, check_dtype=False)
    poses = predictions.merge(ranks, on=IDS, validate="one_to_one")
    if not np.isfinite(poses[ERROR]).all():
        raise ValueError("Every pose needs a finite ligand RMSD")

    errors = top10_errors(poses)
    budget, limits = sensitivity(first, errors)
    summary = paired_summary(errors)
    tables = {
        "budget_sensitivity.csv": budget,
        "rmsd_sensitivity.csv": limits,
        "top10_rmsd.csv": errors,
        "top10_rmsd_summary.csv": summary,
        "unbound_gains.csv": unbound_gains(poses, errors),
    }
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if args.output:
            table.to_csv(args.output / name, index=False, float_format="%.12g")
        else:
            pd.testing.assert_frame_equal(
                pd.read_csv(RESULTS / name),
                table,
                check_dtype=False,
                check_exact=False,
                rtol=1e-10,
                atol=1e-10,
            )
    print(
        limits[["mode", "rmsd_cutoff", "available", "descriptors", "ftdmp"]].to_string(index=False)
    )
    print(summary.loc[summary.tie_order == "archived"].to_string(index=False))


if __name__ == "__main__":
    main()
