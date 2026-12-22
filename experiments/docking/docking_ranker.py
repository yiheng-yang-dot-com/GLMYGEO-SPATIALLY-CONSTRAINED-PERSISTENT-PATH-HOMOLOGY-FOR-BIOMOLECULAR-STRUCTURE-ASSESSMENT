#!/usr/bin/env python3
"""Protein-DNA ranking with nested leave-one-target-out evaluation.

Grouped inner folds determine supervised features, training scope, consensus
parameters and diversification. Both forms of each held-out target stay together.
"""

import glob
import json
import math
import os
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from docking_diversification import choose_radius

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK

RUN = WORK / "docking"
INPUTS = RUN / "inputs"
POOLS = RUN / "pools"
OUT = RUN / "results"
OUT.mkdir(parents=True, exist_ok=True)

CSPPH_PREFIXES = (
    "tau_2_",
    "tau_3_",
    "tau_4_",
    "eta_3_",
    "eta_4_",
    "delta_tau_",
    "path_support_",
    "scale_0_",
    "scale_0.5_",
    "scale_2_",
    "persistence_",
)


def load_full_pd_table():
    df = pd.read_parquet(RUN / "data/norm.parquet")
    if "target" not in df.columns:
        tmap = pd.concat(
            [
                pd.read_csv(RUN / "data/targets_bound.csv"),
                pd.read_csv(RUN / "data/targets_unbound.csv"),
            ]
        )[["structure_id", "target"]].drop_duplicates("structure_id")
        df = df.merge(tmap, on="structure_id", how="left")

    cons = pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(str(INPUTS / "consensus/*.parquet")))],
        ignore_index=True,
    )
    wcols = [c for c in cons.columns if c.startswith("wc_")]
    df = df.merge(
        cons[["structure_id", "mode", "target"] + wcols],
        on=["structure_id", "mode", "target"],
        how="left",
    )

    c2 = pd.read_parquet(INPUTS / "cspph_features.parquet")
    if os.environ.get("CSW_CORRECTIONS"):
        corrected = pd.read_parquet(Path(os.environ["CSW_CORRECTIONS"]) / "pd.parquet")
        corrected = corrected.set_index("structure_id", verify_integrity=True)
        if set(corrected.index) != set(c2.structure_id) or not c2.structure_id.is_unique:
            raise ValueError("Docking correction IDs differ from structure IDs")
        c2[corrected.columns] = corrected.loc[c2.structure_id].to_numpy()
    c2cols = [c for c in c2.columns if c.startswith("c2_")]
    df = df.merge(c2[["structure_id"] + c2cols], on="structure_id", how="left")

    phys = pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(str(POOLS / "phys_*.parquet")))],
        ignore_index=True,
    )
    phcols = [c for c in phys.columns if c.startswith("ph_")]
    df = df.merge(
        phys[["structure_id", "mode", "target"] + phcols],
        on=["structure_id", "mode", "target"],
        how="left",
    )

    # Normalize independently in each candidate pool, without reference labels.
    rel_src = [c for c in (c2cols + phcols + wcols) if c in df.columns]
    grp = df.groupby(["target", "mode"])
    new_cols = {}
    for c in rel_src:
        s = df[c].astype(np.float32)
        mu = grp[c].transform("mean").astype(np.float32)
        sd = grp[c].transform("std").fillna(1.0).replace(0.0, 1.0).astype(np.float32)
        new_cols[f"{c}__z"] = ((s - mu) / np.maximum(sd, 1e-6)).astype(np.float32)
        new_cols[f"{c}__pct"] = grp[c].rank(pct=True).astype(np.float32)
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # Rank physical scores after applying a steric clash penalty.
    for e_col in ("ph_tot_energy", "ph_e_density", "ph_elec_net", "ph_hbond_base"):
        if e_col in df.columns:
            # Lower energy is better -> negate; penalize high clash percentile
            clean_score = -df[f"{e_col}__z"] - 0.75 * np.maximum(0.0, df["ph_clash_pen__z"])
            df[f"{e_col}__tour_pct"] = (
                df.assign(_cs=clean_score)
                .groupby(["target", "mode"])["_cs"]
                .rank(pct=True)
                .astype(np.float32)
            )

    f64 = [c for c in df.columns if df[c].dtype == np.float64]
    df[f64] = df[f64].astype(np.float32)
    return df


def get_feature_cols(df):
    meta_ban = {
        "structure_id",
        "group",
        "kind",
        "bound_protocol",
        "label_cadscore",
        "label_site_cadscore",
        "label_ligand_rmsd",
        "base_ftdmp_rank",
        "mode",
        "ftdmp_rank",
        "rmsd",
        "target",
        "n_failed_parse",
    }
    cols = []
    for c in df.columns:
        if (
            c in meta_ban
            or "ftdmp" in c.lower()
            or "label" in c.lower()
            or "rmsd" in c.lower()
            or "cadscore" in c.lower()
        ):
            continue
        if c.startswith("topo_"):
            continue
        if df[c].dtype in (np.float32, np.float64, np.int64, np.int32):
            cols.append(c)
    return cols


def load_all_sim_matrices():
    sims = {}
    for f in sorted(glob.glob(str(POOLS / "sim_*.pkl"))):
        d = pickle.load(open(f, "rb"))
        sims[(d["mode"], d["target"])] = d
    return sims


def compute_cspph_jury_score(
    sids_df,
    rank_vectors,
    sim_pack,
    slices=(5, 8, 12, 16, 20, 30),
    cluster_thr=0.88,
    w_cw=0.65,
    w_pose=0.35,
    pose_sigma=6.5,
):
    """Aggregate witness-contact similarities and DNA-pose similarity across top-L lists."""
    sid_to_idx = {s: i for i, s in enumerate(sim_pack["sids"])}
    perm = [sid_to_idx.get(s, -1) for s in sids_df]
    n = len(sids_df)
    if any(p < 0 for p in perm) or n == 0:
        raise ValueError("Incomplete pool similarity matrix")

    idx = np.asarray(perm, dtype=int)
    S_cw = (
        0.25 * sim_pack["S_W22"][np.ix_(idx, idx)]
        + 0.45 * sim_pack["S_W28"][np.ix_(idx, idx)]
        + 0.30 * sim_pack["S_W34"][np.ix_(idx, idx)]
    )
    R_dna = sim_pack["R_dna"][np.ix_(idx, idx)]
    K_pose = np.exp(-0.5 * (R_dna / pose_sigma) ** 2)
    S_comb = w_cw * S_cw + w_pose * K_pose
    np.fill_diagonal(S_comb, 1.0)

    slice_profiles = []
    for rv in rank_vectors:
        order = np.argsort(-rv)  # descending score = top ranks first
        # Greedy cluster representatives so near-identical poses (>= cluster_thr) don't double-vote
        reps = []
        for ii in order:
            if all(S_comb[ii, r] < cluster_thr for r in reps):
                reps.append(ii)
            if len(reps) >= max(slices):
                break
        if not reps:
            reps = list(order[: max(slices)])
        for L in slices:
            sel = reps[: min(L, len(reps))]
            # Mean similarity of every candidate i to top-L non-redundant representatives
            prof = S_comb[:, sel].mean(axis=1)
            slice_profiles.append(prof)
        # Full-pool background slice (scaled by 0.1, matching voronota_ranks_jury_score)
        slice_profiles.append(0.10 * S_comb.mean(axis=1))

    M = np.vstack(slice_profiles)  # (n_slices_total, n)
    # Sort descending per candidate across slices: blend max + top-3 mean for stability
    M_sorted = np.sort(M, axis=0)[::-1]
    jury_max = M_sorted[0]
    jury_top3 = M_sorted[: min(3, len(M_sorted))].mean(axis=0)
    return 0.55 * jury_max + 0.45 * jury_top3


def spearman_select(tr_df, cols, K):
    gm = (tr_df["target"] + "_" + tr_df["mode"]).values
    _, inv = np.unique(gm, return_inverse=True)
    X = np.nan_to_num(tr_df[cols].values.astype(np.float32), nan=0.0)
    y = -np.log(np.clip(tr_df["label_ligand_rmsd"].values, 0.2, None))
    scores = np.zeros(len(cols), dtype=np.float64)
    n_g = 0
    for g in np.unique(inv):
        ii = np.where(inv == g)[0]
        if len(ii) < 5:
            continue
        xr = np.argsort(np.argsort(X[ii], axis=0), axis=0).astype(np.float32)
        yr = np.argsort(np.argsort(y[ii])).astype(np.float32)
        xs = xr - xr.mean(0)
        ys = yr - yr.mean()
        denom = np.sqrt((xs * xs).sum(0)) * math.sqrt(float((ys * ys).sum()))
        valid = denom > 1e-9
        if valid.any():
            scores[valid] += np.abs((xs[:, valid] * ys[:, None]).sum(0) / denom[valid])
            n_g += 1
    top = np.argsort(-scores)[:K]
    return [cols[i] for i in top if scores[i] > 0]


def fit_multiview_heads(tr_df, te_df, sel_cols, seeds=(0, 1, 2)):
    """Return raw predictions from the available classification, rank and regression heads."""
    X_tr = tr_df[sel_cols].values.astype(np.float32)
    X_te = te_df[sel_cols].values.astype(np.float32)
    rmsd = tr_df["label_ligand_rmsd"].values
    cad = tr_df["label_cadscore"].values
    grp_str = (tr_df["target"] + "_" + tr_df["mode"]).values

    order = np.argsort(grp_str, kind="stable")
    _, counts = np.unique(grp_str[order], return_counts=True)
    rel_y = np.select(
        [rmsd <= 2.5, rmsd <= 5.0, rmsd <= 10.0, rmsd <= 16.0], [4, 3, 2, 1], default=0
    )

    preds_by_head = {"clf10": [], "clf6": [], "lrank": [], "reg_comb": []}
    base_p = dict(
        learning_rate=0.04,
        num_leaves=47,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=2.0,
        n_jobs=4,
        verbose=-1,
    )

    for s in seeds:
        m1 = lgb.LGBMClassifier(n_estimators=380, random_state=s, **base_p)
        m1.fit(X_tr, (rmsd <= 10.0).astype(int))
        preds_by_head["clf10"].append(m1.predict_proba(X_te)[:, 1])

        if (rmsd <= 6.0).sum() >= 20:
            m2 = lgb.LGBMClassifier(n_estimators=350, random_state=s + 10, **base_p)
            m2.fit(X_tr, (rmsd <= 6.0).astype(int))
            preds_by_head["clf6"].append(m2.predict_proba(X_te)[:, 1])

        m3 = lgb.LGBMRanker(objective="lambdarank", n_estimators=350, random_state=s + 20, **base_p)
        m3.fit(X_tr[order], rel_y[order], group=counts)
        preds_by_head["lrank"].append(m3.predict(X_te))

        # Joint regression target combines negative log RMSD and the CAD score.
        y_reg = -np.log(np.clip(rmsd, 0.3, None)) + 2.5 * np.nan_to_num(cad, nan=0.0)
        m4 = lgb.LGBMRegressor(n_estimators=380, random_state=s + 30, **base_p)
        m4.fit(X_tr, y_reg)
        preds_by_head["reg_comb"].append(m4.predict(X_te))

    out = {}
    for k, lst in preds_by_head.items():
        if lst:
            out[k] = np.mean(lst, axis=0)
    return out


def pct_rank(v):
    return pd.Series(v).rank(pct=True).values


def score_pool_candidates(sub_df, head_preds_sub, sim_pack, cfg):
    """Combine single-pose heads + physics tour ranks + CS-PPH Jury on one (target, mode) pool."""
    sids = sub_df["structure_id"].values
    rv_ml = []
    for k in ("clf10", "clf6", "lrank", "reg_comb"):
        if k in head_preds_sub:
            rv_ml.append(pct_rank(head_preds_sub[k]))
    ml_mean = np.mean(rv_ml, axis=0)

    # Pure-physics tournament ranks (analogous to FIVb_iface_energy_rank & tour_rank)
    rv_phys = []
    for col in (
        "ph_tot_energy__tour_pct",
        "ph_e_density__tour_pct",
        "c2_cw_h1_tot__pct",
        "wc_W2p8_n__pct",
    ):
        if col in sub_df.columns:
            rv_phys.append(sub_df[col].fillna(0.5).values)

    rank_inputs = list(rv_ml)
    if cfg["include_phys_in_jury"] and rv_phys:
        rank_inputs.extend(rv_phys[:2])

    if cfg["alpha_jury"] == 0:
        return ml_mean
    jury_s = compute_cspph_jury_score(
        sids,
        rank_inputs,
        sim_pack,
        slices=cfg["slices"],
        cluster_thr=cfg["cluster_thr"],
        w_cw=cfg["w_cw"],
        w_pose=1.0 - cfg["w_cw"],
        pose_sigma=cfg["pose_sigma"],
    )
    alpha = cfg["alpha_jury"]
    return (1.0 - alpha) * ml_mean + alpha * pct_rank(jury_s)


JURY_CANDIDATE_CFGS = [
    {
        "name": "pure_ml",
        "alpha_jury": 0.0,
        "slices": (5, 10, 20),
        "cluster_thr": 0.88,
        "w_cw": 0.65,
        "pose_sigma": 6.5,
        "include_phys_in_jury": False,
    },
    {
        "name": "jury_tight",
        "alpha_jury": 0.55,
        "slices": (4, 6, 8, 12, 16, 20),
        "cluster_thr": 0.88,
        "w_cw": 0.65,
        "pose_sigma": 6.0,
        "include_phys_in_jury": True,
    },
    {
        "name": "jury_strong",
        "alpha_jury": 0.75,
        "slices": (5, 7, 10, 14, 18, 22),
        "cluster_thr": 0.90,
        "w_cw": 0.70,
        "pose_sigma": 6.0,
        "include_phys_in_jury": True,
    },
    {
        "name": "jury_pure",
        "alpha_jury": 0.90,
        "slices": (5, 6, 8, 10, 13, 16, 20),
        "cluster_thr": 0.90,
        "w_cw": 0.65,
        "pose_sigma": 5.5,
        "include_phys_in_jury": True,
    },
    {
        "name": "jury_wide_unb",
        "alpha_jury": 0.60,
        "slices": (5, 10, 15, 25, 40),
        "cluster_thr": 0.85,
        "w_cw": 0.75,
        "pose_sigma": 8.0,
        "include_phys_in_jury": False,
    },
    {
        "name": "jury_ml_unb",
        "alpha_jury": 0.35,
        "slices": (5, 10, 20, 35),
        "cluster_thr": 0.85,
        "w_cw": 0.80,
        "pose_sigma": 8.0,
        "include_phys_in_jury": False,
    },
]

_GLOBAL_DF = None
_GLOBAL_COLS = None
_GLOBAL_SIMS = None
_GROUP_SCORES = None


def group_scores(df, columns):
    """Precompute separable per-target contributions; folds sum training groups only."""
    scores = {}
    for key, group in df.groupby(["target", "mode"]):
        x = np.nan_to_num(group[columns].to_numpy(dtype=np.float32), nan=0.0)
        y = -np.log(np.clip(group.label_ligand_rmsd.to_numpy(), 0.2, None))
        xr = np.argsort(np.argsort(x, axis=0), axis=0).astype(np.float32)
        yr = np.argsort(np.argsort(y)).astype(np.float32)
        xs = xr - xr.mean(0)
        ys = yr - yr.mean()
        denom = np.sqrt((xs * xs).sum(0)) * math.sqrt(float((ys * ys).sum()))
        scores[key] = np.divide(
            np.abs((xs * ys[:, None]).sum(0)), denom, out=np.zeros_like(denom), where=denom > 1e-9
        )
    return scores


def fold_columns(training_targets, mode):
    def best(keys, count):
        score = np.zeros(len(_GLOBAL_COLS), dtype=np.float64)
        for key in sorted(keys):
            score += _GROUP_SCORES[key]
        return [_GLOBAL_COLS[i] for i in np.argsort(-score)[:count] if score[i] > 0]

    per_mode = best([(t, mode) for t in training_targets], 180)
    pooled = best([(t, m) for t in training_targets for m in ("bound", "unbound")], 120)
    return list(dict.fromkeys(per_mode + pooled))[:240]


def eval_outer_target(target):
    t0 = time.time()
    df = _GLOBAL_DF
    sims = _GLOBAL_SIMS

    tr_all = df[df["target"] != target].reset_index(drop=True)
    te_all = df[df["target"] == target].reset_index(drop=True)

    training_targets = set(tr_all["target"])
    if target in training_targets or len(training_targets) != 46:
        raise ValueError("Invalid outer split")
    fold_records = {}
    gkf = GroupKFold(n_splits=5)
    oof_preds = {mode: {"permode": {}, "pooled": {}} for mode in ("bound", "unbound")}

    for mode in ("bound", "unbound"):
        tr_m = tr_all[tr_all["mode"] == mode].reset_index(drop=True)
        fold_records[mode] = []
        for f_tr_i, f_va_i in gkf.split(tr_m, groups=tr_m["target"]):
            va_targets = set(tr_m.iloc[f_va_i]["target"].unique())
            inner_train = training_targets - va_targets
            sel = fold_columns(inner_train, mode)
            fold_records[mode].append(sorted(va_targets))
            d_va = tr_m.iloc[f_va_i]
            # permode fit
            hp_pm = fit_multiview_heads(tr_m.iloc[f_tr_i], d_va, sel, seeds=(0,))
            # pooled fit
            d_tr_pool = tr_all[~tr_all["target"].isin(va_targets)]
            hp_pl = fit_multiview_heads(d_tr_pool, d_va, sel, seeds=(0,))
            # A head with too few positives is omitted, including in inner voting.
            for scope, heads in (("permode", hp_pm), ("pooled", hp_pl)):
                for k, v in heads.items():
                    out = oof_preds[mode][scope].setdefault(k, np.full(len(tr_m), np.nan))
                    out[f_va_i] = v
        for scope in ("permode", "pooled"):
            if any(not np.isfinite(v).all() for v in oof_preds[mode][scope].values()):
                raise ValueError(
                    f"Head missing from one or more validation folds: {target}/{mode}/{scope}"
                )

    chosen_cfg = {}
    selected_radius = {}
    radius_scores = {}
    for mode in ("bound", "unbound"):
        tr_m = tr_all[tr_all["mode"] == mode].reset_index(drop=True)
        best = (-1, -1, -1e9, "permode", JURY_CANDIDATE_CFGS[0])
        for scope in ("permode", "pooled", "blend"):
            for jcfg in JURY_CANDIDATE_CFGS:
                t1 = t5 = t10 = 0
                r1_list = []
                for tgt, sub in tr_m.groupby("target"):
                    ii = sub.index.values
                    if scope == "blend":
                        hp = {
                            k: 0.5 * pct_rank(oof_preds[mode]["permode"][k][ii])
                            + 0.5 * pct_rank(oof_preds[mode]["pooled"][k][ii])
                            for k in oof_preds[mode]["permode"]
                        }
                    else:
                        hp = {k: oof_preds[mode][scope][k][ii] for k in oof_preds[mode][scope]}
                    sc = score_pool_candidates(sub, hp, sims[(mode, tgt)], jcfg)
                    r = sub.iloc[np.argsort(-sc)]["label_ligand_rmsd"].values
                    t1 += int(r[0] <= 10.0)
                    t5 += int((r[:5] <= 10.0).any())
                    t10 += int((r[:10] <= 10.0).any())
                    r1_list.append(float(r[0]))
                # Inner metric tuple: prioritize Top-1 + Top-10 + Top-5 + (-mean top1 rmsd)
                key = (t1 + 0.6 * t10 + 0.3 * t5, t1, -float(np.mean(r1_list)))
                if key > best[:3]:
                    best = (*key, scope, jcfg)
        chosen_cfg[mode] = (best[3], best[4])

        # The chosen model already has honest inner predictions for all 46 targets.
        scope, jcfg = chosen_cfg[mode]
        groups = []
        for tgt, sub in tr_m.groupby("target"):
            ii = sub.index.values
            if scope == "blend":
                hp = {
                    k: 0.5 * pct_rank(oof_preds[mode]["permode"][k][ii])
                    + 0.5 * pct_rank(oof_preds[mode]["pooled"][k][ii])
                    for k in oof_preds[mode]["permode"]
                }
            else:
                hp = {k: arr[ii] for k, arr in oof_preds[mode][scope].items()}
            scores = pct_rank(score_pool_candidates(sub, hp, sims[(mode, tgt)], jcfg))
            groups.append(
                (sub.structure_id.values, scores, sims[(mode, tgt)], sub.label_ligand_rmsd.values)
            )
        selected_radius[mode], radius_scores[mode] = choose_radius(groups)

    audit = {
        "validation_targets": fold_records,
        "radius_objectives": radius_scores,
        "chosen_radius": selected_radius,
        "configuration": chosen_cfg,
    }
    (OUT / f"selection_{target}.json").write_text(json.dumps(audit, indent=2))

    # Single scopes use five seeds. The two-scope blend uses three per scope.
    out_rows = []
    for mode in ("bound", "unbound"):
        te_m = te_all[te_all["mode"] == mode].reset_index(drop=True)
        tr_m = tr_all[tr_all["mode"] == mode].reset_index(drop=True)
        sel = fold_columns(training_targets, mode)
        scope, jcfg = chosen_cfg[mode]

        if scope == "permode":
            hp = fit_multiview_heads(tr_m, te_m, sel, seeds=(0, 1, 2, 3, 4))
        elif scope == "pooled":
            hp = fit_multiview_heads(tr_all, te_m, sel, seeds=(0, 1, 2, 3, 4))
        else:
            hp1 = fit_multiview_heads(tr_m, te_m, sel, seeds=(0, 1, 2))
            hp2 = fit_multiview_heads(tr_all, te_m, sel, seeds=(0, 1, 2))
            hp = {k: 0.5 * pct_rank(hp1[k]) + 0.5 * pct_rank(hp2[k]) for k in hp1}

        sc_pure = score_pool_candidates(te_m, hp, sims[(mode, target)], jcfg)
        sc_pure_pct = pct_rank(sc_pure)

        # Remove the consensus vote while retaining the fitted prediction heads.
        ml_only = np.mean([pct_rank(v) for v in hp.values()], axis=0)

        sub_out = te_m[
            ["structure_id", "target", "mode", "label_ligand_rmsd", "label_cadscore", "ftdmp_rank"]
        ].copy()
        sub_out["score_cspph_jury"] = sc_pure_pct
        sub_out["score_cspph_single"] = ml_only
        sub_out["chosen_scope"] = scope
        sub_out["chosen_jury"] = jcfg["name"]
        sub_out["radius"] = selected_radius[mode]
        out_rows.append(sub_out)

    res_df = pd.concat(out_rows, ignore_index=True)
    print(
        f"Done target {target} in {time.time() - t0:.1f}s | "
        f"bound=({chosen_cfg['bound'][0]},{chosen_cfg['bound'][1]['name']}) "
        f"unbound=({chosen_cfg['unbound'][0]},{chosen_cfg['unbound'][1]['name']})",
        flush=True,
    )
    return res_df


def evaluate_predictions_table(df, score_col):
    out = {}
    for mode, g in df.groupby("mode"):
        t1 = t5 = t10 = orc = 0
        rhos = []
        r1s = []
        for tgt, s in g.groupby("target"):
            s2 = s.drop_duplicates("structure_id").sort_values(score_col, ascending=False)
            r = s2["label_ligand_rmsd"].values
            t1 += int(r[0] <= 10.0)
            t5 += int((r[:5] <= 10.0).any())
            t10 += int((r[:10] <= 10.0).any())
            orc += int((r <= 10.0).any())
            r1s.append(float(r[0]))
            rho = spearmanr(s2[score_col].values, s2["label_cadscore"].values).statistic
            if not np.isnan(rho):
                rhos.append(float(rho))
        out[mode] = {
            "n_targets": int(g["target"].nunique()),
            "Top1": int(t1),
            "Top5": int(t5),
            "Top10": int(t10),
            "Oracle": int(orc),
            "CAD_Spearman": round(float(np.mean(rhos)), 4),
            "Mean_Top1_RMSD": round(float(np.mean(r1s)), 2),
        }
    return out


def main():
    global _GLOBAL_DF, _GLOBAL_COLS, _GLOBAL_SIMS, _GROUP_SCORES
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("Loading full PD feature table & similarity matrices...", flush=True)
    df = load_full_pd_table()
    cols = get_feature_cols(df)
    sims = load_all_sim_matrices()
    print(
        f"Loaded {len(df)} rows, {len(cols)} features, {len(sims)} pool matrices in {time.time() - t0:.1f}s",
        flush=True,
    )

    # Retain the columns used by worker processes.
    keep_meta = [
        "structure_id",
        "target",
        "mode",
        "label_ligand_rmsd",
        "label_cadscore",
        "ftdmp_rank",
    ]
    _GLOBAL_DF = df[keep_meta + cols].copy()
    _GLOBAL_COLS = cols
    _GLOBAL_SIMS = sims

    targets = sorted(_GLOBAL_DF["target"].unique())
    if len(targets) != 47 or len(df) != 18800 or not df.structure_id.is_unique:
        raise ValueError("Expected 47 targets and 18,800 unique candidate poses")
    if not (df.groupby(["target", "mode"]).size() == 200).all() or len(sims) != 94:
        raise ValueError("Expected 94 complete 200-pose pools")
    _GROUP_SCORES = group_scores(_GLOBAL_DF, cols)
    start = int(os.environ.get("TARGET_START", "0"))
    stop = int(os.environ.get("TARGET_STOP", str(len(targets))))
    nproc = int(os.environ.get("NPROC", "6"))
    # Linux workers inherit the shared feature table and per-target statistics.
    with get_context("fork").Pool(nproc) as pool:
        for frame in pool.imap_unordered(eval_outer_target, targets[start:stop]):
            target = frame.target.iloc[0]
            frame.to_parquet(OUT / f"fold_{target}.parquet", index=False)
    if start == 0 and stop >= len(targets):
        combine_predictions()


def combine_predictions():
    frames = [pd.read_parquet(f) for f in sorted(OUT.glob("fold_*.parquet"))]
    predictions = pd.concat(frames, ignore_index=True)
    counts = predictions.groupby(["target", "mode"]).size()
    if (
        len(frames) != 47
        or len(counts) != 94
        or not (counts == 200).all()
        or not predictions.structure_id.is_unique
        or predictions.target.nunique() != 47
    ):
        raise ValueError("Missing, duplicated or incomplete outer folds")
    predictions.to_parquet(OUT / "predictions.parquet", index=False)


if __name__ == "__main__":
    main()
