#!/usr/bin/env python3
"""Assess RNA model quality across CASP editions with grouped nested validation.

For each edition, feature selection and calibration use its training collection
alone. The correlation and peak scores share fitted heads. The no-consensus
variant omits the C4' similarity vote but retains within-pool normalization.
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from paths import DATA, WORK, REPO  # noqa: E402
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import glob
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

RR = WORK / "rna/base_tables"  # candidate manifest, geometry, potentials, other topologies
C2 = WORK / "cspph_features"  # output of experiments/features/compute_cspph_features.py
RUNR = WORK / "rna"
RNA_WORK = WORK / "rna"
OUT = WORK / "rna/results"
OUT.mkdir(parents=True, exist_ok=True)

TOPO_NAMES = [
    "distance_graph",
    "vietoris_rips",
    "cech",
    "dowker",
    "radial_lower_star",
    "ordinary_glmy",
]


def load_all():
    man = pd.read_csv(RR / "model_level_tables/rna_candidate_manifest.csv")
    lab = pd.read_csv(RNA_WORK / "rna_local_lddt_labels_fixed.csv")
    geo = pd.read_csv(RR / "model_level_tables/rna_geometry_features.csv")
    topo = pd.read_csv(RR / "model_level_tables/rna_topology/rna_topology_model_features.csv")

    base = (
        man[["structure_id", "target_id", "dataset"]]
        .merge(lab[["structure_id", "label_local_lddt"]], on="structure_id")
        .merge(geo, on="structure_id", how="left")
        .merge(topo, on="structure_id", how="left")
    )

    pot_rows = []
    merged_pot = RNA_WORK / "statistical_potentials_casp.csv"
    if merged_pot.exists():
        pot_rows = [
            tuple(r)
            for r in pd.read_csv(merged_pot, float_precision="round_trip").itertuples(index=False)
        ]
    for run in [] if pot_rows else glob.glob(str(RR / "non_topology_baselines/results/run_*")):
        for f in glob.glob(run + "/summary_shard_*.tsv"):
            for line in open(f):
                t = line.rstrip("\n").split("\t")
                if len(t) >= 11:
                    try:
                        pot_rows.append((Path(t[1]).stem, float(t[2]), float(t[5]), float(t[7])))
                    except ValueError:
                        pass
    pot_casp = pd.DataFrame(
        pot_rows, columns=["structure_id", "pot_DFIRE", "pot_rsRNASP", "pot_cgRNASP"]
    ).drop_duplicates("structure_id")

    dec = pd.read_csv(RUNR / "rsrnasp_decoy_labels.csv")[
        ["structure_id", "target_id", "dataset", "label_local_lddt"]
    ]
    pot_dec = pd.read_parquet(RNA_WORK / "decoy_potentials.parquet")
    pot_all = pd.concat([pot_casp, pot_dec], ignore_index=True).drop_duplicates("structure_id")

    df = pd.concat([base, dec], ignore_index=True)
    df = df[df["label_local_lddt"].notna()].reset_index(drop=True)
    df = df.merge(pot_all, on="structure_id", how="left")

    merged_c2 = C2 / "rna_cspph_features.parquet"
    if merged_c2.exists():
        c2 = pd.read_parquet(merged_c2)
    else:
        frames = []
        for f in sorted(
            glob.glob(str(C2 / "out_rna/*.parquet")) + glob.glob(str(C2 / "out_decoy/*.parquet"))
        ):
            d = pd.read_parquet(f)
            d["structure_id"] = Path(f).stem
            frames.append(d)
        c2 = pd.concat(frames, ignore_index=True)
    c2 = c2.drop_duplicates("structure_id")
    if os.environ.get("CSW_CORRECTIONS"):
        corrected = pd.concat(
            [
                pd.read_parquet(Path(os.environ["CSW_CORRECTIONS"]) / (name + ".parquet"))
                for name in ("rna", "decoy")
            ]
        ).set_index("structure_id", verify_integrity=True)
        if set(corrected.index) != set(c2.structure_id):
            raise ValueError("RNA correction IDs differ from cached structure IDs")
        c2[corrected.columns] = corrected.loc[c2.structure_id].to_numpy()
    df = df.merge(c2, on="structure_id", how="left", validate="one_to_one")

    phys = pd.read_parquet(RNA_WORK / "rna_physics_all.parquet")
    pcols = [c for c in phys.columns if c.startswith("phys_")]
    df = df.merge(phys[["structure_id"] + pcols], on="structure_id", how="left")

    fallback_nt = (
        (df["c2_n_verts"].values / 3.0) if "c2_n_verts" in df.columns else np.full(len(df), 90.0)
    )
    n_nt = np.maximum(
        1.0,
        df["phys_n_nt"].fillna(pd.Series(fallback_nt, index=df.index)).values.astype(np.float32),
    )
    df["feat_log_nt"] = np.log1p(n_nt)

    for p in ("pot_DFIRE", "pot_rsRNASP", "pot_cgRNASP"):
        v = -df[p].values.astype(np.float32)
        df[f"{p}_neg_per_nt"] = v / n_nt
        df[f"{p}_neg_per_nt08"] = v / (n_nt**0.80)

    edge_col = next((c for c in ("c2_n_edges", "c2_n_e", "c2_edges") if c in df.columns), None)
    n_e = (
        np.maximum(1.0, df[edge_col].fillna(1.0).values.astype(np.float32))
        if edge_col
        else (n_nt * 6.0)
    )

    c2_cols = [
        c
        for c in df.columns
        if c.startswith("c2_") and df[c].dtype in (np.float32, np.float64, np.int64, np.int32)
    ]
    int_dict = {}
    for c in c2_cols:
        int_dict[f"{c}__per_nt"] = df[c].values.astype(np.float32) / n_nt
        if any(k in c for k in ("tot", "n_", "betti", "cnt", "pers")):
            int_dict[f"{c}__per_e"] = df[c].values.astype(np.float32) / n_e
    df = pd.concat([df, pd.DataFrame(int_dict, index=df.index)], axis=1)

    sims = pickle.load(open(RNA_WORK / "rna_pool_lddt_matrices.pkl", "rb"))
    pool_mean_lddt = np.full(len(df), np.nan, dtype=np.float32)
    pool_top10_lddt = np.full(len(df), np.nan, dtype=np.float32)
    pool_max_lddt = np.full(len(df), np.nan, dtype=np.float32)
    pool_q75_lddt = np.full(len(df), np.nan, dtype=np.float32)

    sid_to_row = {s: i for i, s in enumerate(df["structure_id"].values)}
    for (ds, tgt), (sids, S) in sims.items():
        if len(sids) < 2:
            continue
        for i, s in enumerate(sids):
            ri = sid_to_row.get(s)
            if ri is None:
                continue
            others = np.delete(S[i], i)
            so = np.sort(others)[::-1]
            pool_mean_lddt[ri] = float(others.mean()) * 100.0
            pool_top10_lddt[ri] = float(so[: min(10, len(so))].mean()) * 100.0
            pool_max_lddt[ri] = float(so[0]) * 100.0
            pool_q75_lddt[ri] = float(np.quantile(others, 0.75)) * 100.0

    df["cons_lddt_mean"] = pool_mean_lddt
    df["cons_lddt_top10"] = pool_top10_lddt
    df["cons_lddt_max"] = pool_max_lddt
    df["cons_lddt_q75"] = pool_q75_lddt

    key_signals = [
        "pot_DFIRE_neg_per_nt",
        "pot_rsRNASP_neg_per_nt",
        "pot_cgRNASP_neg_per_nt",
        "phys_clash04_per_nt",
        "phys_clash_e_per_nt",
        "phys_wc_hbond_per_nt",
        "phys_stack_per_nt",
        "phys_rg_norm",
        "cons_lddt_mean",
        "cons_lddt_top10",
    ] + [c for c in c2_cols if any(k in c for k in ("dif_", "gap", "wit_", "cw_h1", "pw_h1"))][:45]
    key_signals = [c for c in dict.fromkeys(key_signals) if c in df.columns]

    grp = df.groupby(["dataset", "target_id"])
    rel_cols = {}
    for c in key_signals:
        v = df[c].astype(np.float32)
        mu = grp[c].transform("mean").astype(np.float32)
        sd = grp[c].transform("std").fillna(1.0).replace(0.0, 1.0).astype(np.float32)
        rel_cols[f"{c}__pz"] = ((v - mu) / np.maximum(sd, 1e-5)).astype(np.float32)
        rel_cols[f"{c}__ppct"] = grp[c].rank(pct=True).astype(np.float32)

    # Pure statistical-potential composite pool rank (clash-penalized rsRNASP + DFIRE + cgRNASP)
    pot_comp = (
        0.50 * rel_cols["pot_rsRNASP_neg_per_nt__pz"]
        + 0.30 * rel_cols["pot_DFIRE_neg_per_nt__pz"]
        + 0.20 * rel_cols["pot_cgRNASP_neg_per_nt__pz"]
        - 0.35 * np.maximum(0.0, rel_cols["phys_clash04_per_nt__pz"])
    )
    rel_cols["pot_composite__pz"] = pot_comp.astype(np.float32)
    df = pd.concat([df, pd.DataFrame(rel_cols, index=df.index)], axis=1)
    return df, sims


def diversify_topk_ids(g_df, score_vec, sims, sim_thr=0.88, k_max=10):
    """Retain the leader and defer models too similar to an already selected model."""
    sids = g_df["structure_id"].values
    order = list(np.argsort(-score_vec))
    if sim_thr >= 0.999:
        return [sids[i] for i in order[:k_max]]
    key = (g_df["dataset"].iloc[0], g_df["target_id"].iloc[0])
    if key not in sims:
        return [sids[i] for i in order[:k_max]]
    sids_m, S = sims[key]
    smap = {s: i for i, s in enumerate(sids_m)}
    m_idx = [smap.get(s, -1) for s in sids]
    if any(i < 0 for i in m_idx):
        return [sids[i] for i in order[:k_max]]
    SubS = S[np.ix_(m_idx, m_idx)]
    picked = []
    deferred = []
    for pos in order:
        if len(picked) < k_max and any(SubS[pos, p] >= sim_thr for p in picked):
            deferred.append(pos)
        else:
            picked.append(pos)
    full = picked + deferred
    return [sids[i] for i in full[:k_max]]


def evaluate_official_rna(df_eval, score_corr, score_peak=None, sims=None, div_thr=1.0):
    """Compute the RNArank metrics on the specified candidate set.
    - rho_global_pooled (abs)
    - rho_global_mean_target (absolute and signed)
    - auc_lddt75 (ROC-AUC for lDDT_RNA > 75)
    - mean_top1_lddt
    - top5_success_pct and top10_success_pct (overlap with the five best models)
    """
    if score_peak is None:
        score_peak = score_corr
    d = df_eval.assign(sc=score_corr, sp=score_peak)
    rho_pool = abs(float(spearmanr(d["sc"], d["label_local_lddt"]).statistic))
    per_abs = []
    per_signed = []
    top1_lddts = []
    t5_hits = []
    t10_hits = []

    for _, g in d.groupby("target_id"):
        if g["sc"].nunique() > 1 and g["label_local_lddt"].nunique() > 1:
            r = float(spearmanr(g["sc"], g["label_local_lddt"]).statistic)
            if not np.isnan(r):
                per_abs.append(abs(r))
                per_signed.append(r)
        g_true = g.sort_values("label_local_lddt", ascending=False)
        true_top5 = set(g_true["structure_id"].iloc[:5])

        if sims is not None and div_thr < 0.999:
            pred_ids = diversify_topk_ids(g, g["sp"].values, sims, sim_thr=div_thr, k_max=10)
            top1_id = pred_ids[0]
            top1_lddts.append(
                float(g.loc[g["structure_id"] == top1_id, "label_local_lddt"].iloc[0])
            )
            t5_hits.append(int(len(set(pred_ids[:5]) & true_top5) > 0))
            t10_hits.append(int(len(set(pred_ids[:10]) & true_top5) > 0))
        else:
            g_pred = g.sort_values("sp", ascending=False)
            top1_lddts.append(float(g_pred["label_local_lddt"].iloc[0]))
            t5_hits.append(int(len(set(g_pred["structure_id"].iloc[:5]) & true_top5) > 0))
            t10_hits.append(int(len(set(g_pred["structure_id"].iloc[:10]) & true_top5) > 0))

    auc75 = float(roc_auc_score(d["label_local_lddt"] > 75.0, d["sc"]))
    return {
        "n_targets": int(d["target_id"].nunique()),
        "n_models": int(len(d)),
        "rho_global_pooled": round(rho_pool, 4),
        "rho_global_mean_target_abs": round(float(np.mean(per_abs)), 4),
        "rho_global_mean_target_signed": round(float(np.mean(per_signed)), 4),
        "auc_lddt75": round(auc75, 4),
        "mean_top1_lddt": round(float(np.mean(top1_lddts)), 2),
        "top5_success_pct": round(100.0 * float(np.mean(t5_hits)), 1),
        "top10_success_pct": round(100.0 * float(np.mean(t10_hits)), 1),
    }


def apply_pool_jury(df_sub, single_pred, sims, temp=6.0, top_frac=0.20):
    out = np.copy(single_pred).astype(np.float64)
    for (ds, tgt), g in df_sub.groupby(["dataset", "target_id"]):
        if (ds, tgt) not in sims or len(g) < 3:
            continue
        sids_m, S = sims[(ds, tgt)]
        smap = {s: i for i, s in enumerate(sids_m)}
        rows = g.index.values
        m_idx = [smap.get(s, -1) for s in g["structure_id"].values]
        if any(i < 0 for i in m_idx):
            continue
        idx = np.asarray(m_idx, dtype=int)
        SubS = S[np.ix_(idx, idx)].astype(np.float64)
        q = single_pred[rows].astype(np.float64)
        k_top = max(3, int(round(len(q) * top_frac)))
        top_i = np.argsort(-q)[:k_top]
        z = (q[top_i] - np.max(q[top_i])) / max(1.0, temp)
        w = np.exp(z)
        w /= w.sum()
        SubS_nd = SubS.copy()
        np.fill_diagonal(SubS_nd, 0.0)
        np.fill_diagonal(SubS_nd, SubS_nd.max(axis=1))
        out[rows] = (SubS_nd[:, top_i] @ w) * 100.0
    return out


def select_features(tr_df, cols, K):
    if len(cols) <= K:
        return list(cols)
    X = np.nan_to_num(tr_df[cols].values.astype(np.float32), nan=0.0)
    y = tr_df["label_local_lddt"].values.astype(np.float32)
    g_rho = np.zeros(len(cols), dtype=np.float64)
    for j in range(len(cols)):
        if np.std(X[:, j]) > 1e-8:
            r = spearmanr(X[:, j], y).statistic
            if not np.isnan(r):
                g_rho[j] = abs(float(r))
    t_rho = np.zeros(len(cols), dtype=np.float64)
    cnt = 0
    for _, g in tr_df.groupby(["dataset", "target_id"]):
        if len(g) < 8 or g["label_local_lddt"].nunique() < 3:
            continue
        ii = g.index.values
        Xg = np.nan_to_num(tr_df.loc[ii, cols].values.astype(np.float32), nan=0.0)
        yg = tr_df.loc[ii, "label_local_lddt"].values.astype(np.float32)
        xr = np.argsort(np.argsort(Xg, axis=0), axis=0).astype(np.float32)
        yr = np.argsort(np.argsort(yg)).astype(np.float32)
        xs = xr - xr.mean(0)
        ys = yr - yr.mean()
        denom = np.sqrt((xs * xs).sum(0)) * float(np.sqrt((ys * ys).sum()))
        valid = denom > 1e-8
        t_rho[valid] += np.abs((xs[:, valid] * ys[:, None]).sum(0) / denom[valid])
        cnt += 1
    if cnt > 0:
        t_rho /= float(cnt)
    comb = 0.45 * g_rho + 0.55 * t_rho
    return [cols[i] for i in np.argsort(-comb)[:K] if comb[i] > 0]


def fit_dual_heads(tr_df, te_df, g_cols, r_cols, seeds=(0, 1, 2)):
    Xg_tr = np.nan_to_num(tr_df[g_cols].values.astype(np.float32), nan=0.0)
    Xg_te = np.nan_to_num(te_df[g_cols].values.astype(np.float32), nan=0.0)
    y_tr = tr_df["label_local_lddt"].values.astype(np.float32)

    scaler = RobustScaler().fit(Xg_tr)
    ridge = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(scaler.transform(Xg_tr), y_tr)
    p_ridge = np.clip(ridge.predict(scaler.transform(Xg_te)), 0.0, 100.0)

    pg = []
    for s in seeds:
        m1 = lgb.LGBMRegressor(
            n_estimators=320,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=35,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=s,
            n_jobs=4,
            verbose=-1,
        )
        m1.fit(tr_df[g_cols].values.astype(np.float32), y_tr)
        pg.append(m1.predict(te_df[g_cols].values.astype(np.float32)))
        m2 = HistGradientBoostingRegressor(
            max_iter=280,
            learning_rate=0.035,
            max_leaf_nodes=31,
            min_samples_leaf=35,
            l2_regularization=5.0,
            random_state=s + 50,
        )
        m2.fit(tr_df[g_cols].values.astype(np.float32), y_tr)
        pg.append(m2.predict(te_df[g_cols].values.astype(np.float32)))
    pred_global = 0.25 * p_ridge + 0.75 * np.mean(pg, axis=0)

    t_key_tr = (tr_df["dataset"] + "__" + tr_df["target_id"]).values
    y_res = (
        y_tr - tr_df.groupby(["dataset", "target_id"])["label_local_lddt"].transform("mean").values
    )
    Xr_tr = tr_df[r_cols].values.astype(np.float32)
    Xr_te = te_df[r_cols].values.astype(np.float32)

    order = np.argsort(t_key_tr, kind="stable")
    _, counts = np.unique(t_key_tr[order], return_counts=True)
    # The highest relevance tier contains models in the top four percent.
    pct_tr = tr_df.groupby(["dataset", "target_id"])["label_local_lddt"].rank(pct=True).values
    rel_y = np.select(
        [pct_tr >= 0.96, pct_tr >= 0.90, pct_tr >= 0.75, pct_tr >= 0.50], [4, 3, 2, 1], default=0
    )

    pr, pk = [], []
    for s in seeds:
        mr = lgb.LGBMRegressor(
            n_estimators=320,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=s + 100,
            n_jobs=4,
            verbose=-1,
        )
        mr.fit(Xr_tr, y_res)
        pr.append(mr.predict(Xr_te))

        mlr = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=320,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=25,
            colsample_bytree=0.65,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=s + 200,
            n_jobs=4,
            verbose=-1,
        )
        mlr.fit(Xr_tr[order], rel_y[order], group=counts)
        pk.append(mlr.predict(Xr_te))

    tmp = te_df[["dataset", "target_id"]].copy()
    tmp["res"] = np.mean(pr, axis=0)
    tmp["rk"] = np.mean(pk, axis=0)
    grp = tmp.groupby(["dataset", "target_id"])
    res_c = (tmp["res"] - grp["res"].transform("mean")).values
    rk_sd = grp["rk"].transform("std").fillna(1.0).replace(0.0, 1.0).values
    rk_z = (tmp["rk"] - grp["rk"].transform("mean")).values / np.maximum(rk_sd, 1e-5)
    return pred_global, res_c, rk_z


def build_config_cols(df):
    base_ban = {
        "structure_id",
        "target_id",
        "dataset",
        "label_local_lddt",
        "pot_DFIRE",
        "pot_rsRNASP",
        "pot_cgRNASP",
        "phys_n_nt",
    }
    c2_int = [
        c
        for c in df.columns
        if c.startswith("c2_")
        and (
            "__per_" in c
            or "q50" in c
            or "q90" in c
            or "mean" in c
            or "frac" in c
            or "ratio" in c
            or "__p" in c
        )
    ]
    c2_pw_only = [c for c in c2_int if not any(k in c for k in ("cw_", "dif_", "gap", "wit_"))]
    c2_no_dif = [c for c in c2_int if "dif_" not in c]
    c2_no_gap = [c for c in c2_int if "gap" not in c]

    pot_cols = [c for c in df.columns if c.startswith("pot_") and c not in base_ban]
    phys_geom = [
        c
        for c in df.columns
        if (c.startswith("phys_") or c.startswith("geometry_") or c == "feat_log_nt")
        and c not in base_ban
    ]
    cons_cols = [c for c in df.columns if c.startswith("cons_")]
    topo_groups = {m: [c for c in df.columns if c.startswith(f"topology_{m}_")] for m in TOPO_NAMES}

    cfgs = {
        "CS-PPH (full)": (c2_int + pot_cols + phys_geom + cons_cols, True),
        "CS-PPH Single-Model (No Pool Consensus)": (c2_int + pot_cols + phys_geom, False),
        "w/o CW-PW Diff Block": (c2_no_dif + pot_cols + phys_geom + cons_cols, True),
        "w/o Joint-Gap Block": (c2_no_gap + pot_cols + phys_geom + cons_cols, True),
        "PW Filtration Only (No CW/Gap/Wit)": (c2_pw_only + pot_cols + phys_geom + cons_cols, True),
        "w/o Statistical Potentials (CS-PPH + Geom + Pool)": (c2_int + phys_geom + cons_cols, True),
        "CS-PPH Only (Single-Model Pure Topology)": (c2_int, False),
        "Potentials + Geometry Only (No CS-PPH, Single-Model)": (pot_cols + phys_geom, False),
    }
    for m in TOPO_NAMES:
        cfgs[f"Topo+{m}_Alone"] = (topo_groups[m], False)
    return cfgs


def casp_family(target):
    # CASP16 labels the two prediction stages R0xxx and R1xxx.
    return target.split("v", 1)[0][2:]


def validation_groups(train):
    """Group prediction stages, reference variants and repeated submitted geometry."""
    target = (train["dataset"] + "__" + train["target_id"]).values
    parent = {k: k for k in target}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    families = {}
    for name in sorted(parent):
        dataset, tid = name.split("__", 1)
        if dataset.startswith("CASP"):
            parent[name] = families.setdefault((dataset, casp_family(tid)), name)
    geometry = [c for c in train if c.startswith("geometry_")]
    seen = {}
    for i, row in enumerate(train[geometry].itertuples(index=False, name=None)):
        sid = train.structure_id.iat[i]
        if "TS" not in sid or train.dataset.iat[i] == "rsRNASP" or not np.isfinite(row).all():
            continue
        key = (train.dataset.iat[i], sid.split("TS", 1)[1], *row)
        previous = seen.setdefault(key, target[i])
        a, b = sorted((root(previous), root(target[i])))
        parent[b] = a
    return np.asarray([root(k) for k in target]), {k: root(k) for k in sorted(parent)}


def eval_suite(task_tag, tr_df, te_df, sims, cfgs):
    tr_df = tr_df.reset_index(drop=True)
    te_df = te_df.reset_index(drop=True)

    full_cols, _ = cfgs["CS-PPH (full)"]
    sm_cols, _ = cfgs["CS-PPH Single-Model (No Pool Consensus)"]

    def training_columns(train, columns, n_global, n_rank):
        global_pool = [c for c in columns if not c.endswith(("__pz", "__ppct"))]
        return select_features(train, global_pool, n_global), select_features(
            train, columns, n_rank
        )

    inner_folds = []
    gkf = GroupKFold(n_splits=5)
    grps, target_groups = validation_groups(tr_df)
    oof_sg = np.zeros(len(tr_df))
    oof_sr = np.zeros(len(tr_df))
    oof_sk = np.zeros(len(tr_df))
    oof_pg = np.zeros(len(tr_df))
    oof_pr = np.zeros(len(tr_df))
    oof_pk = np.zeros(len(tr_df))

    workers = int(os.environ.get("RNA_WORKERS", "1"))

    def fit_inner(indices):
        f_tr, f_va = indices
        dtr = tr_df.iloc[f_tr].reset_index(drop=True)
        dva = tr_df.iloc[f_va].reset_index(drop=True)
        sm_g, sm_r = training_columns(dtr, sm_cols, 110, 140)
        sel_g, sel_r = training_columns(dtr, full_cols, 120, 160)
        single = fit_dual_heads(dtr, dva, sm_g, sm_r, seeds=(0,))
        pooled = fit_dual_heads(dtr, dva, sel_g, sel_r, seeds=(0,))
        return f_va, single, pooled

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f_va, single, pooled in pool.map(fit_inner, gkf.split(tr_df, groups=grps)):
            inner_folds.append(sorted(set(grps[f_va])))
            oof_sg[f_va], oof_sr[f_va], oof_sk[f_va] = single
            oof_pg[f_va], oof_pr[f_va], oof_pk[f_va] = pooled
            print(f"{task_tag}: completed inner fold {len(inner_folds)}", flush=True)

    sm_oof = oof_sg + 0.8 * oof_sr + 1.8 * oof_sk
    jury_oof = apply_pool_jury(tr_df, sm_oof, sims, temp=6.0, top_frac=0.20)
    corr_oof = 0.35 * oof_pg + 0.65 * jury_oof + 0.6 * oof_pr + 1.5 * oof_pk

    # Select score weights and the diversity threshold from inner predictions.
    pot_z_tr = tr_df["pot_composite__pz"].fillna(0.0).values
    best_peak = (-1e9, (0.35, 3.0, 0.88))
    for w_sm in (0.25, 0.50, 0.75):
        for w_pot in (0.0, 2.5, 5.0, 8.0):
            sp_oof = (1.0 - w_sm) * corr_oof + w_sm * sm_oof + w_pot * pot_z_tr
            for dthr in (0.82, 0.86, 0.90, 0.94, 1.0):
                m = evaluate_official_rna(tr_df, corr_oof, sp_oof, sims=sims, div_thr=dthr)
                val_obj = (
                    m["mean_top1_lddt"]
                    + 0.25 * m["top5_success_pct"]
                    + 0.15 * m["top10_success_pct"]
                )
                if val_obj > best_peak[0]:
                    best_peak = (val_obj, (w_sm, w_pot, dthr))
    w_sm_opt, w_pot_opt, dthr_opt = best_peak[1]
    print(
        f"[{task_tag}] Inner-CV selected peak params: w_sm={w_sm_opt}, w_pot={w_pot_opt}, div_thr={dthr_opt}",
        flush=True,
    )

    metadata = {
        "validation_groups": inner_folds,
        "target_to_group": target_groups,
        "training_structures": len(tr_df),
        "w_sm": w_sm_opt,
        "w_pot": w_pot_opt,
        "div_thr": dthr_opt,
    }
    (OUT / f"selection_{task_tag}.json").write_text(json.dumps(metadata, indent=2))
    sm_g, sm_r = training_columns(tr_df, sm_cols, 110, 140)
    rows = []
    # Pre-fit single-model reference for Jury weighting when use_pool=True
    sg_te_ref, sr_te_ref, sk_te_ref = fit_dual_heads(
        tr_df, te_df, sm_g, sm_r, seeds=(0, 1, 2, 3, 4)
    )
    sm_te_ref = sg_te_ref + 0.8 * sr_te_ref + 1.8 * sk_te_ref

    def fit_variant(item):
        cname, (ccols, use_pool) = item
        ccols = [c for c in ccols if c in df_cols_set(tr_df)]
        if not ccols:
            raise ValueError(f"Missing input features for {cname}")
        gp = [c for c in ccols if not c.endswith(("__pz", "__ppct"))]
        if not gp:
            gp = ccols
        sg_c = select_features(tr_df, gp, min(120, len(gp)))
        sr_c = select_features(tr_df, ccols, min(160, len(ccols)))
        seeds = (0, 1, 2, 3, 4)
        pg_te, pr_te, pk_te = fit_dual_heads(tr_df, te_df, sg_c, sr_c, seeds=seeds)

        if use_pool:
            # If config has its own single-model features, compute its own pool jury weight
            sm_sub_cols = [c for c in ccols if not c.startswith("cons_")]
            sm_gp = [c for c in sm_sub_cols if not c.endswith(("__pz", "__ppct"))] or sm_sub_cols
            a_s, b_s, c_s = (
                (sg_te_ref, sr_te_ref, sk_te_ref)
                if cname == "CS-PPH (full)"
                else fit_dual_heads(
                    tr_df,
                    te_df,
                    select_features(tr_df, sm_gp, min(110, len(sm_gp))),
                    select_features(tr_df, sm_sub_cols, min(140, len(sm_sub_cols))),
                    seeds=seeds,
                )
            )
            sm_cur = a_s + 0.8 * b_s + 1.8 * c_s
            jury_te = apply_pool_jury(te_df, sm_cur, sims, temp=6.0, top_frac=0.20)
            sc_corr = 0.35 * pg_te + 0.65 * jury_te + 0.6 * pr_te + 1.5 * pk_te
            has_pot = any(c.startswith("pot_") for c in ccols)
            pz = te_df["pot_composite__pz"].fillna(0.0).values if has_pot else 0.0
            sc_peak = (
                (1.0 - w_sm_opt) * sc_corr
                + w_sm_opt * sm_cur
                + (w_pot_opt * pz if has_pot else 0.0)
            )
            m = evaluate_official_rna(te_df, sc_corr, sc_peak, sims=sims, div_thr=dthr_opt)
        else:
            sc_corr = pg_te + 0.8 * pr_te + 1.8 * pk_te
            has_pot = any(c.startswith("pot_") for c in ccols)
            pz = te_df["pot_composite__pz"].fillna(0.0).values if has_pot else 0.0
            sc_peak = sc_corr + (0.5 * w_pot_opt * pz if has_pot else 0.0)
            m = evaluate_official_rna(te_df, sc_corr, sc_peak, sims=None, div_thr=1.0)

        row = {"task": task_tag, "variant": cname, **m}
        print(row, flush=True)

        if cname in ("CS-PPH (full)", "CS-PPH Single-Model (No Pool Consensus)"):
            p_df = te_df[["structure_id", "target_id", "dataset", "label_local_lddt"]].copy()
            p_df["score_corr"] = sc_corr
            p_df["score_peak"] = sc_peak
            prefix = "predictions" if cname == "CS-PPH (full)" else "no_consensus"
            p_df.to_parquet(OUT / f"{prefix}_{task_tag}.parquet", index=False)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(fit_variant, cfgs.items()):
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT / f"table_{task_tag}.csv", index=False)
    return rows


def df_cols_set(df):
    return set(df.columns)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, sims = load_all()
    cfgs = build_config_cols(df)

    train_forward = df[df["dataset"].isin(["CASP15", "rsRNASP"])].copy()
    test_forward = df[df["dataset"] == "CASP16"].copy()
    edition = os.environ.get("CASP_EDITION", "both")
    if edition not in ("15", "16", "both"):
        raise ValueError("CASP_EDITION must be 15, 16 or both")
    if edition in ("16", "both"):
        eval_suite("CASP16", train_forward, test_forward, sims, cfgs)

    hits_f = RUNR / "c16_vs_c15_hits.tsv"
    excl_16 = {line.split("\t")[0] for line in open(hits_f) if line.strip()}
    families = {casp_family(t) for t in excl_16}
    excl_16.update(
        t
        for t in df.loc[df.dataset == "CASP16", "target_id"].unique()
        if casp_family(t) in families
    )
    train_reverse = pd.concat(
        [
            df[df["dataset"] == "rsRNASP"],
            df[(df["dataset"] == "CASP16") & (~df["target_id"].isin(excl_16))],
        ],
        ignore_index=True,
    )
    test_reverse = df[df["dataset"] == "CASP15"].copy()
    if edition in ("15", "both"):
        eval_suite("CASP15", train_reverse, test_reverse, sims, cfgs)


if __name__ == "__main__":
    main()
