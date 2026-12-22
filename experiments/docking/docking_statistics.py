#!/usr/bin/env python3
"""Exact Top-k curves (k = 1..20) and per-target first-success ranks for the reported
CS-PPH docking ranking and for the official FTDMP ranking on the same 200 poses."""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from paths import DATA, WORK, REPO  # noqa: E402
import json
from math import comb
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from docking_diversification import diversify_order
from docking_ranker import OUT, RUN, combine_predictions, load_all_sim_matrices


def first_hit(errors):
    positions = np.flatnonzero(errors <= 10.0)
    return int(positions[0] + 1) if positions.size else 10**6


def paired(x, y, k):
    a = int(((x <= k) & (y > k)).sum())
    b = int(((x > k) & (y <= k)).sum())
    n = a + b
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2**n)
    return {
        "both": int(((x <= k) & (y <= k)).sum()),
        "cspph_only": a,
        "ftdmp_only": b,
        "mcnemar_exact_p": round(p, 4),
    }


def summarize(frame, score, name, sims=None):
    rows = []
    for (mode, target), group in frame.groupby(["mode", "target"]):
        s = group[score].to_numpy()
        rmsd = group.label_ligand_rmsd.to_numpy()
        if sims is None:
            order = np.argsort(-s)
        else:
            order = diversify_order(
                group.structure_id.to_numpy(), s, sims[mode, target], float(group.radius.iloc[0])
            )
        rows.append(
            {
                "target": target,
                "mode": mode,
                "variant": name,
                "first": first_hit(rmsd[order]),
                "rmsd": rmsd[order[0]],
                "rho": spearmanr(s, group.label_cadscore).statistic,
            }
        )
    return pd.DataFrame(rows)


def table(frame):
    rows = []
    for (name, mode), g in frame.groupby(["variant", "mode"], sort=False):
        if len(g) != 47 or not g.target.is_unique:
            raise ValueError(f"Incomplete target list: {name}, {mode}")
        rows.append(
            {
                "variant": name,
                "mode": mode,
                "n_targets": len(g),
                **{f"Top{k}": int((g["first"] <= k).sum()) for k in (1, 5, 10)},
                "CAD_Spearman": round(float(g.rho.mean()), 4),
                "Mean_Top1_RMSD": round(float(g.rmsd.mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def main():
    combine_predictions()
    pred = pd.read_parquet(OUT / "predictions.parquet")
    sims = load_all_sim_matrices()
    selections = {}
    all_targets = set(pred.target)
    for target, group in pred.groupby("target"):
        details = json.loads((OUT / f"selection_{target}.json").read_text())
        for mode, pool in group.groupby("mode"):
            inner = details["validation_targets"][mode]
            validation = [item for fold in inner for item in fold]
            if (
                len(inner) != 5
                or len(validation) != 46
                or set(validation) != all_targets - {target}
            ):
                raise ValueError(f"Inner fold mismatch for {target}/{mode}")
            objectives = details["radius_objectives"][mode]
            selected = float(max(objectives, key=objectives.get))
            if not pool.radius.eq(selected).all():
                raise ValueError(f"Radius mismatch for {target}/{mode}")
        selections[target] = details
    (OUT / "selection_folds.json").write_text(json.dumps(selections, indent=2))
    full = summarize(pred, "score_cspph_jury", "CS-PPH (Full)", sims)
    raw = summarize(pred, "score_cspph_jury", "w/o Basin Diversification")
    single = summarize(pred, "score_cspph_single", "w/o CW-Jury (Single-Pose CS-PPH)")
    order = np.empty(len(pred), dtype=int)
    for key, group in pred.groupby(["mode", "target"]):
        indices = diversify_order(
            group.structure_id.to_numpy(),
            group.score_cspph_jury.to_numpy(),
            sims[key],
            float(group.radius.iloc[0]),
        )
        order[group.index.to_numpy()[indices]] = np.arange(1, len(group) + 1)
    pred["final_rank"] = order
    pred.to_csv(OUT / "predictions.csv", index=False)
    official = summarize(pred.assign(official=-pred.ftdmp_rank), "official", "FTDMP")
    hits = full.merge(
        official, on=["target", "mode"], validate="one_to_one", suffixes=("_cs", "_ft")
    )
    hits = hits.rename(
        columns={"first_cs": "cspph_first_success_rank", "first_ft": "ftdmp_first_success_rank"}
    )
    hits[["target", "mode", "cspph_first_success_rank", "ftdmp_first_success_rank"]].replace(
        10**6, ""
    ).to_csv(OUT / "first_success_rank.csv", index=False)
    pairs = {}
    curves = {"k": np.arange(1, 21)}
    for mode, g in hits.groupby("mode"):
        x, y = g.cspph_first_success_rank, g.ftdmp_first_success_rank
        pairs[mode] = {f"pairs_top{k}": paired(x, y, k) for k in (1, 5, 10)}
        curves[f"cspph_{mode}"] = [(x <= k).sum() for k in curves["k"]]
        curves[f"ftdmp_{mode}"] = [(y <= k).sum() for k in curves["k"]]
    pd.DataFrame(curves).to_csv(OUT / "topk_curves.csv", index=False)
    (OUT / "paired_comparison.json").write_text(json.dumps(pairs, indent=2))
    scores = [full, raw, single]
    files = sorted((RUN / "abl_folds").glob("abl_*.parquet"))
    if len(files) != 47:
        raise ValueError("Expected 47 comparison folds")
    trained = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    reuse = os.environ.get("CSW_REUSE_CONTROLS")
    if reuse:
        controls = pd.concat(
            [pd.read_parquet(f) for f in sorted(Path(reuse).glob("abl_*.parquet"))],
            ignore_index=True,
        )
        keep = controls.variant.str.endswith("_Alone") | (
            controls.variant == "Traditional + Physics Only (No CS-PPH)"
        )
        trained = pd.concat([trained, controls[keep]], ignore_index=True)
    if trained.variant.nunique() != 11:
        raise ValueError("Missing comparison variant")
    for name, group in trained.groupby("variant"):
        if (
            len(group) != len(pred)
            or not group.structure_id.is_unique
            or set(group.structure_id) != set(pred.structure_id)
        ):
            raise ValueError(f"Comparison pool mismatch: {name}")
        scores.append(summarize(group, "score", name))
    results = table(pd.concat(scores, ignore_index=True))
    controls = results.variant.str.startswith("Topo+")
    results[~controls].to_csv(OUT / "ablation_table.csv", index=False)
    results[controls | results.variant.isin([full.variant.iloc[0], single.variant.iloc[0]])].to_csv(
        OUT / "topology_controls.csv", index=False
    )


if __name__ == "__main__":
    main()
