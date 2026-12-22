#!/usr/bin/env python3
"""Single-protocol report for the complete zinc model.

Re-runs the 'Full' variant exactly as in the ablation run (same cache, same
training targets, same ensembles, same validation grids) and records every
statistic used in the paper from that one run:
  * Metal3D 189 sites at 5 A: validation operating point with precision >= 0.935
    (the rule used for all ablation rows) and the unconstrained max-F1 point;
  * ZincSight 86 sites at 2 A and 5 A from the same predictions; PR-AUC at both;
  * 32-structure holdout, 1 A one-to-one: mean and median error;
  * structure-level bootstrap 95% intervals (10,000 resamples);
  * per-structure predicted coordinates and probabilities.
"""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zinc_pipeline as Z  # noqa: E402

WORK = Z.WORK_ZN
OUT = WORK / "report"
OUT.mkdir(parents=True, exist_ok=True)


def recs_of(by_split, names):
    out = []
    for n in names:
        out.extend(by_split[n])
    return out


def per_structure(pred, truth, radius):
    rows = {}
    for pid in truth:
        m = Z.evaluate_m3d_official(
            {pid: pred.get(pid, np.zeros((0, 3)))}, {pid: truth[pid]}, radius
        )
        rows[pid] = (m["TP"], m["FP"], m["sites"])
    return rows


def boot_f1(rows, n=10000, seed=0):
    pids = list(rows)
    a = np.array([rows[p] for p in pids], float)
    rng = np.random.default_rng(seed)
    f1, pr, rc = [], [], []
    for _ in range(n):
        s = a[rng.integers(0, len(pids), len(pids))].sum(0)
        p = s[0] / max(1, s[0] + s[1])
        r = s[0] / max(1, s[2])
        f1.append(2 * p * r / max(1e-9, p + r))
        pr.append(p)
        rc.append(r)
    q = lambda v: [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]
    return {"F1_CI": q(f1), "P_CI": q(pr), "R_CI": q(rc)}


def boot_hungarian(pred, truth, radius, n=10000, seed=0):
    rows = {}
    for pid in truth:
        m = Z.evaluate_hungarian_1to1(
            {pid: pred.get(pid, np.zeros((0, 3)))}, {pid: truth[pid]}, radius
        )
        rows[pid] = (m["matched"], m["predictions"], m["references"])
    pids = list(rows)
    a = np.array([rows[p] for p in pids], float)
    rng = np.random.default_rng(seed)
    f1 = []
    for _ in range(n):
        s = a[rng.integers(0, len(pids), len(pids))].sum(0)
        f1.append(2 * s[0] / max(1, s[1] + s[2]))
    return [round(float(np.quantile(f1, 0.025)), 4), round(float(np.quantile(f1, 0.975)), 4)]


def main():
    from study_splits import check_cache

    with (WORK / "data/featurized_cache.pkl").open("rb") as source:
        by_split = pickle.load(source)
    check_cache(by_split)
    all_idx = list(range(len(Z.FEATURE_NAMES)))
    strip = lambda recs: [
        {**r, "feats": r["feats"][:, all_idx] if len(r["feats"]) else r["feats"]} for r in recs
    ]

    tr = strip(recs_of(by_split, ["ion_train", "m3d_train"]))
    va_all = strip(recs_of(by_split, ["m3d_val", "ion_val"]))
    va_ion = strip(by_split["ion_val"])
    te59 = strip(by_split["test59"])
    fr32 = strip(by_split["holdout32"])

    X5, m5, y5 = Z.build_training_arrays(tr, target_key="tr_2", pos_r=1.55, neg_r=4.50)
    X3, m3, y3 = Z.build_training_arrays(tr, target_key="tr_3", pos_r=1.25, neg_r=4.00)
    sc5 = Z.EnsembleScorer(seeds=(0, 1, 2)).fit(X5, m5, y5)
    sc3 = Z.EnsembleScorer(seeds=(0, 1, 2)).fit(X3, m3, y3)

    def pred_raw(recs, w3):
        res = {}
        for r in recs:
            if len(r["pts"]) == 0:
                res[r["pid"]] = (r["pts"], np.zeros(0))
            else:
                p = (1 - w3) * sc5.predict_proba(r["feats"], r["motifs"]) + w3 * sc3.predict_proba(
                    r["feats"], r["motifs"]
                )
                res[r["pid"]] = (r["pts"], p)
        return res

    sel = lambda pts, sc, th, cr: Z.consolidate_predictions(pts, sc, th, cr)[0]
    sel_w = lambda pts, sc, th, cr: Z.consolidate_predictions(pts, sc, th, cr)
    th_grid = np.concatenate([np.linspace(0.10, 0.90, 41), np.linspace(0.91, 0.99, 17)])

    # Metal3D 5 A: two validation rules on the same validation predictions
    vt_all = {r["pid"]: r["tr_all"] for r in va_all}
    vraw5 = pred_raw(va_all, 0.50)
    best_hp, best_any = (-1.0, None, None), (-1.0, None, None)
    for cr in (2.5, 3.0):
        for th in th_grid:
            m = Z.evaluate_m3d_official({p: sel(*vraw5[p], th, cr) for p in vt_all}, vt_all, 5.0)
            if m["F1"] > best_any[0]:
                best_any = (m["F1"], (cr, float(th)), m)
            if m["P"] >= 0.935 and m["F1"] > best_hp[0]:
                best_hp = (m["F1"], (cr, float(th)), m)

    # ZincSight 2 A
    vt_3 = {r["pid"]: r["tr_3"] for r in va_all}
    vraw3 = pred_raw(va_all, 1.0)
    best_zs = (-1.0, (2.5, 0.5), None)
    for cr in (2.5, 3.0):
        for th in th_grid:
            m = Z.evaluate_m3d_official({p: sel(*vraw3[p], th, cr) for p in vt_3}, vt_3, 2.0)
            if m["F1"] > best_zs[0]:
                best_zs = (m["F1"], (cr, float(th)), m)

    # Holdout 1 A one-to-one
    vt_ion = {r["pid"]: r["tr_all"] for r in va_ion}
    vraw_i = pred_raw(va_ion, 0.70)
    best_fr = (-1.0, (2.5, 0.5), None)
    for cr in (2.5, 3.0):
        for th in th_grid:
            m = Z.evaluate_hungarian_1to1({p: sel(*vraw_i[p], th, cr) for p in vt_ion}, vt_ion, 1.0)
            if m["F1"] > best_fr[0]:
                best_fr = (m["F1"], (cr, float(th)), m)

    t_all = {r["pid"]: r["tr_all"] for r in te59}
    t_3 = {r["pid"]: r["tr_3"] for r in te59}
    traw5 = pred_raw(te59, 0.50)
    traw3 = pred_raw(te59, 1.0)
    (cr_hp, th_hp), (cr_f1, th_f1), (cr2, th2) = best_hp[1], best_any[1], best_zs[1]
    p189_hp = {p: sel(*traw5[p], th_hp, cr_hp) for p in t_all}
    p189_f1 = {p: sel(*traw5[p], th_f1, cr_f1) for p in t_all}
    p86 = {p: sel(*traw3[p], th2, cr2) for p in t_3}
    fr_t = {r["pid"]: r["tr_all"] for r in fr32}
    fraw = pred_raw(fr32, 0.70)
    crf, thf = best_fr[1]
    pfr = {p: sel(*fraw[p], thf, crf) for p in fr_t}

    pr2, pr2c = Z.evaluate_pr_auc_sitewise(traw3, t_3, 2.0, cluster_radius=cr2)
    pr5, pr5c = Z.evaluate_pr_auc_sitewise(traw3, t_3, 5.0, cluster_radius=cr2)

    rep = {
        "protocol": "Three-seed ensembles. Metal3D and ZincSight use the combined validation set. The 32-structure holdout uses ion_val only.",
        "classifier_mix": {
            "training": [
                {"minimum_ligands": 2, "positive_A": 1.55, "negative_A": 4.50},
                {"minimum_ligands": 3, "positive_A": 1.25, "negative_A": 4.00},
            ],
            "fixed_second_weight": {"metal3d": 0.50, "zincsight": 1.00, "holdout": 0.70},
        },
        "validation": {
            "metal3d_5A_precision_ge_0.935": {
                "cluster_r": cr_hp,
                "cutoff": th_hp,
                "val": best_hp[2],
            },
            "metal3d_5A_max_f1": {"cluster_r": cr_f1, "cutoff": th_f1, "val": best_any[2]},
            "zincsight_2A_max_f1": {"cluster_r": cr2, "cutoff": th2, "val": best_zs[2]},
            "holdout_1A_max_f1": {"cluster_r": crf, "cutoff": thf, "val": best_fr[2]},
        },
        "test": {
            "metal3d_189_5A_precision_rule": Z.evaluate_m3d_official(p189_hp, t_all, 5.0),
            "metal3d_189_5A_max_f1_rule": Z.evaluate_m3d_official(p189_f1, t_all, 5.0),
            "zincsight_86_2A": Z.evaluate_m3d_official(p86, t_3, 2.0),
            "zincsight_86_5A": Z.evaluate_m3d_official(p86, t_3, 5.0),
            "zincsight_86_pr_auc": {
                "2A": pr2,
                "5A": pr5,
                "2A_clustered": pr2c,
                "5A_clustered": pr5c,
            },
            "holdout_32_1A": Z.evaluate_hungarian_1to1(pfr, fr_t, 1.0),
        },
        "bootstrap_95": {
            "metal3d_189_5A_precision_rule": boot_f1(per_structure(p189_hp, t_all, 5.0)),
            "metal3d_189_5A_max_f1_rule": boot_f1(per_structure(p189_f1, t_all, 5.0)),
            "zincsight_86_2A": boot_f1(per_structure(p86, t_3, 2.0)),
            "holdout_32_1A_F1": boot_hungarian(pfr, fr_t, 1.0),
        },
    }
    (OUT / "zinc_full_report.json").write_text(json.dumps(rep, indent=2))

    def dump(pdict, raw, th, cr):
        out = {}
        for pid in pdict:
            pts, probs = sel_w(*raw[pid], th, cr)
            out[pid] = {"xyz": np.asarray(pts).tolist(), "probability": np.asarray(probs).tolist()}
        return out

    preds = {
        "metal3d_189_5A": dump(p189_hp, traw5, th_hp, cr_hp),
        "zincsight_86_2A": dump(p86, traw3, th2, cr2),
        "holdout_32_1A": dump(pfr, fraw, thf, crf),
    }
    (OUT / "zinc_predictions.json").write_text(json.dumps(preds))
    sites = {key: {r["pid"]: r[key].tolist() for r in te59} for key in ("tr_all", "tr_3")}
    (OUT / "site_references.json").write_text(json.dumps(sites, indent=2))
    refs = {pid.lower(): np.asarray(x).tolist() for pid, x in fr_t.items()}
    (OUT / "holdout_references.json").write_text(json.dumps(refs, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)
    print("=== DONE ZINC REPORT ===", flush=True)


if __name__ == "__main__":
    main()
