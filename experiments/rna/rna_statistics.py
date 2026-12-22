#!/usr/bin/env python3
"""Statistics computed directly from the stored test predictions of the reported RNA model.

For each test set: pooled and per-target Spearman, AUC (lDDT > 75), mean Top-1 lDDT,
the oracle Top-1 (best available model per target, to compare with RNArank's 'ideal value'),
and 10,000-resample target-level bootstrap intervals of the per-target mean.
"""

import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

archive = Path(__file__).resolve().parents[2] / "results/rna"
D = sys.argv[1] if len(sys.argv) > 1 else str(archive)
root = Path(D)
tables = sorted(root.glob("table_CASP*.csv"))
if tables:
    raw = pd.concat([pd.read_csv(t) for t in tables], ignore_index=True)
    raw["task"] = raw["task"].map({"CASP16": "CASP16_42", "CASP15": "CASP15_12"})
    if set(raw.task) != {"CASP16_42", "CASP15_12"} or raw.duplicated(["task", "variant"]).any():
        raise ValueError("Expected both CASP editions and unique cohort/variant rows")
    if not raw.groupby("task").size().eq(14).all():
        raise ValueError("Incomplete RNA comparison tables")
    raw["variant"] = raw.variant.replace(
        {
            "CS-PPH Single-Model (No Pool Consensus)": "CS-PPH (no C4' consensus)",
            "CS-PPH Only (Single-Model Pure Topology)": "CS-PPH descriptors only",
            "Potentials + Geometry Only (No CS-PPH, Single-Model)": "Potentials + geometry only",
        }
    )
    is_control = raw.variant.str.startswith("Topo+")
    raw[~is_control].to_csv(root / "ablation_table.csv", index=False)
    raw[is_control | raw.variant.isin(["CS-PPH (full)", "CS-PPH (no C4' consensus)"])].to_csv(
        root / "supplemented_fits.csv", index=False
    )
    main = pd.read_csv(archive / "main_comparison.csv")
    for row in raw[raw.variant == "CS-PPH (full)"].itertuples():
        mask = (main.cohort == row.task + "_targets") & (main.method == "GLMYgeo")
        if mask.sum() != 1:
            raise ValueError("Missing RNA comparison row")
        main.loc[
            mask, ["rho_global_pooled", "rho_target_mean", "AUC_lDDT_gt75", "Mean_Top1_lDDT"]
        ] = [
            row.rho_global_pooled,
            row.rho_global_mean_target_abs,
            row.auc_lddt75,
            row.mean_top1_lddt,
        ]
    main.to_csv(root / "main_comparison.csv", index=False)
out = {}
heads = []
files = sorted(root.glob("predictions_*.parquet")) + sorted(root.glob("no_consensus_*.parquet"))
for f in files or sorted(root.glob("predictions_*.csv")) + sorted(root.glob("no_consensus_*.csv")):
    f = str(f)
    df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
    edition = df.dataset.unique().item()
    if (
        not df.structure_id.is_unique
        or (len(df), df.target_id.nunique())
        != {"CASP15": (1623, 12), "CASP16": (6680, 42)}[edition]
    ):
        raise ValueError("RNA target or model mismatch")
    key = (
        ("no_consensus_" if Path(f).name.startswith("no_consensus_") else "predictions_")
        + edition
        + ".csv"
    )
    if f.endswith(".parquet"):
        df.to_csv(root / key, index=False)
    y = df["label_local_lddt"].to_numpy()
    scale = 100.0 if y.max() <= 1.0 else 1.0
    yy = y * scale
    s = df["score_corr"].to_numpy()
    for score in ("score_corr", "score_peak"):
        z = df[score].to_numpy()
        target_abs = [
            abs(spearmanr(g[score], g.label_local_lddt).statistic)
            for _, g in df.groupby("target_id")
        ]
        leaders = df.groupby("target_id")[score].idxmax()
        heads.append(
            {
                "dataset": edition,
                "variant": "no consensus" if key.startswith("no_consensus") else "full",
                "score": score,
                "rho_pooled": round(abs(float(spearmanr(z, yy).statistic)), 4),
                "rho_target_mean": round(float(np.mean(target_abs)), 4),
                "auc_lddt75": round(float(roc_auc_score(yy > 75, z)), 4),
                "top1_mean_lddt": round(
                    float(df.loc[leaders, "label_local_lddt"].mean()) * scale, 2
                ),
            }
        )
    rho_pool = abs(spearmanr(s, y).correlation)
    per, top1, oracle = {}, [], []
    for t, g in df.groupby("target_id"):
        r = spearmanr(g["score_corr"], g["label_local_lddt"]).correlation
        per[t] = abs(r) if np.isfinite(r) else 0.0
        top1.append(float(g.loc[g["score_peak"].idxmax(), "label_local_lddt"]) * scale)
        oracle.append(float(g["label_local_lddt"].max()) * scale)
    vals = np.array(list(per.values()))
    rng = np.random.default_rng(0)
    boots = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(10000)]
    try:
        auc = roc_auc_score(yy > 75, s)
    except ValueError:
        auc = float("nan")
    out[key] = {
        "n_models": int(len(df)),
        "n_targets": int(len(per)),
        "label_range": [float(yy.min()), float(yy.max())],
        "rho_pooled": round(float(rho_pool), 4),
        "rho_target_mean": round(float(vals.mean()), 4),
        "rho_target_CI95": [
            round(float(np.quantile(boots, 0.025)), 4),
            round(float(np.quantile(boots, 0.975)), 4),
        ],
        "auc_lddt75": round(float(auc), 4),
        "top1_mean_lddt": round(float(np.mean(top1)), 2),
        "oracle_top1_mean_lddt": round(float(np.mean(oracle)), 2),
        "n_targets_rho_ge_0.5": int((vals >= 0.5).sum()),
    }
if tables:
    for row in raw[raw.variant.isin(["CS-PPH (full)", "CS-PPH (no C4' consensus)"])].itertuples():
        prefix = "predictions_" if row.variant == "CS-PPH (full)" else "no_consensus_"
        measured = out[prefix + row.task.split("_")[0] + ".csv"]
        replay = [
            measured[k] for k in ("rho_pooled", "rho_target_mean", "auc_lddt75", "top1_mean_lddt")
        ]
        table_values = [
            row.rho_global_pooled,
            row.rho_global_mean_target_abs,
            row.auc_lddt75,
            row.mean_top1_lddt,
        ]
        if not np.allclose(replay, table_values, rtol=0, atol=1e-8):
            raise ValueError(
                f"Prediction replay differs for {row.task}, {row.variant}: {replay} vs {table_values}"
            )
if len(out) != 4 or len(heads) != 8:
    raise ValueError("Expected both variants and both scores for each edition")
(root / "statistics.json").write_text(json.dumps(out, indent=2))
pd.DataFrame(heads).sort_values(["dataset", "variant", "score"]).to_csv(
    root / "score_heads.csv", index=False
)
print(json.dumps(out, indent=2))
