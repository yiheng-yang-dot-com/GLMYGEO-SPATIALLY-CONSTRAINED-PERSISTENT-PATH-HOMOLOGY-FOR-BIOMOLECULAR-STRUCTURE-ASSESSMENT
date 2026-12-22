"""Summarize sequence-screened fits and complete external prediction pools."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from matched_statistics import grouped_delta

ROOT = Path(__file__).resolve().parents[2] / "results/rna"


def summarize(out, inputs=ROOT, screen=None):
    out.mkdir(exist_ok=True, parents=True)
    primary = pd.read_csv(inputs / "predictions_CASP16.csv").set_index("structure_id")
    family = (
        pd.read_csv(ROOT / "target_ranking.csv")
        .query("method=='GLMYgeo'")
        .set_index("target")
        .group
    )
    screened = screen or inputs / "sequence_screen"
    seeds = pd.read_csv(screened / "seed_predictions.csv").set_index("structure_id")
    labels = ["target_id", "label_local_lddt"]
    records = []
    for prefix in ("predictions", "no_consensus"):
        run = pd.read_parquet(screened / (prefix + "_CASP16.parquet")).set_index("structure_id")
        pd.testing.assert_frame_equal(
            run[labels].sort_index(), primary[labels].sort_index(), check_dtype=False
        )
        seeds[prefix] = run.score_corr
    pd.testing.assert_frame_equal(
        seeds[labels].sort_index(), primary[labels].sort_index(), check_dtype=False
    )
    for target, frame in seeds.groupby("target_id"):
        for name in [n for n in seeds if n not in labels]:
            r = spearmanr(frame.label_local_lddt, frame[name]).statistic
            records.append([target, name, r, abs(r)])
    target_scores = pd.DataFrame(records, columns=["target", "model", "rho", "absolute"])
    target_scores.to_csv(out / "screened_targets.csv", index=False, float_format="%.9f")
    print(target_scores.groupby("model").absolute.mean().to_string())
    external = pd.read_csv(ROOT / "rnarank_scores.csv").set_index("structure_id")
    assert external.index.is_unique and set(external.index) == set(primary.index)
    full = primary.join(external)
    ok = full.predicted_lddt.notna()
    assert (full.loc[ok].mean_local - full.loc[ok].predicted_lddt).abs().max() < 0.04
    rows = []
    for target, d in full.groupby("target_id"):
        row = {"target": target, "models": len(d), "available": d.predicted_lddt.count()}
        if d.predicted_lddt.notna().all():
            for label, corr, peak in (
                ("GLMYgeo", "score_corr", "score_peak"),
                ("RNArank", "predicted_lddt", "predicted_lddt"),
            ):
                rho = spearmanr(d[corr], d.label_local_lddt).statistic
                row[label + "_rho"] = rho
                row[label + "_abs"] = abs(rho)
                row[label + "_first"] = d.label_local_lddt[d[peak].eq(d[peak].max())].mean()
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("target")
    summary.to_csv(out / "external_targets.csv", float_format="%.9f")
    paired = summary.dropna()
    print(len(paired), paired.models.sum(), paired.mean())
    delta = paired.GLMYgeo_abs - paired.RNArank_abs
    print(
        "Mean difference, family interval, wins",
        delta.mean(),
        grouped_delta(delta.to_numpy(), family.loc[paired.index].to_numpy()),
        (delta > 0).sum(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    summarize(args.out, args.input, args.screen)
