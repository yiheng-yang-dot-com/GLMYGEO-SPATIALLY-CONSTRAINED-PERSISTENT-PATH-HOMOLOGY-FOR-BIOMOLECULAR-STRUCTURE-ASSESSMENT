"""Evaluate matched CASP fits from individual predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def grouped_delta(deltas, groups, draws=10000):
    """Resample whole families. Retain equal target weights within each draw."""
    keys, ids = np.unique(groups, return_inverse=True)
    sizes = np.bincount(ids)
    totals = np.bincount(ids, weights=deltas)
    sampled = np.random.default_rng(301).integers(len(keys), size=(draws, len(keys)))
    boot = totals[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    return np.quantile(boot, [0.025, 0.975])


def target_metrics(scores, edition, predictors):
    """Score each target once, averaging lDDT over all joint leaders."""
    for target, group in scores.groupby("target_id"):
        y = group.label_local_lddt
        for model in predictors:
            x = group[model]
            rho = spearmanr(y, x).statistic if x.nunique() > 1 else 0.0
            yield dict(
                edition=edition,
                target=target,
                model=model,
                rho=rho,
                absolute=abs(rho),
                first=y[x == x.max()].mean(),
                leaders=(x == x.max()).sum(),
                first_min=y[x == x.max()].min(),
                first_max=y[x == x.max()].max(),
                n=len(group),
            )


def summarize(root, out):
    out.mkdir(exist_ok=True, parents=True)
    summary, paired, targets = [], [], []
    families = (
        pd.read_csv(root / "target_ranking.csv").query("method == 'GLMYgeo'").set_index("target")
    )
    for edition in ["CASP16", "CASP15"]:
        scores = pd.read_csv(root / f"matched_{edition}.csv")
        predictors = scores.columns[3:].tolist()
        expected = pd.read_csv(root / f"predictions_{edition}.csv")[scores.columns[:3]]
        pd.testing.assert_frame_equal(
            expected.sort_values("structure_id").reset_index(drop=True),
            scores[expected.columns].sort_values("structure_id").reset_index(drop=True),
        )
        if not np.isfinite(scores[predictors]).all().all() or not scores.structure_id.is_unique:
            raise ValueError("Incomplete matched scores")
        targets.extend(target_metrics(scores, edition, predictors))
        part = pd.DataFrame([r for r in targets if r["edition"] == edition])
        summary.append(part.groupby(["edition", "model"])[["rho", "absolute", "first"]].mean())
        table = part.pivot(index="target", columns="model", values="absolute")
        # Resample the same families as the candidate-pool comparison.
        for model, control in [
            ("common_H1", "edge_H1"),
            ("both_H1", "edge_H1"),
            *(("descriptors", name) for name in predictors[4:]),
        ]:
            diff = (table[model] - table[control]).values
            low, high = grouped_delta(diff, families.loc[table.index, "group"].to_numpy())
            paired.append(
                dict(
                    edition=edition,
                    model=model,
                    control=control,
                    gain=diff.mean(),
                    low=low,
                    high=high,
                    wins=(diff > 0).sum(),
                    n=len(diff),
                )
            )
    pd.concat(summary).to_csv(out / "matched_means.csv", float_format="%.8f")
    pd.DataFrame(targets).to_csv(out / "matched_targets.csv", index=False, float_format="%.8f")
    pd.DataFrame(paired).to_csv(out / "matched_differences.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "results/rna",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summarize(args.directory, args.out or args.directory)
