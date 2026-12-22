#!/usr/bin/env python3
"""Ablations and five topological controls and a distance control for the zinc model.

Uses the exact same PDB-disjoint training set (580), combined validation set (70), test set (59), and
holdout set (32). The holdout uses 44 validation structures.
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from paths import DATA  # noqa: E402
from paths import WORK as WORK_ROOT  # noqa: E402
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zinc_pipeline import (
    FEATURE_NAMES,
    EnsembleScorer,
    build_training_arrays,
    consolidate_predictions,
    evaluate_m3d_official,
    evaluate_pr_auc_sitewise,
    evaluate_hungarian_1to1,
    read_protein_assembly,
)
from cspph.topological_controls import METHODS as TOPO5_METHODS, features as topo5_features

WORK = WORK_ROOT / "zinc"
ION = DATA / "zinc/pdb_structures"
TESTSET = DATA / "zinc/metal3d_testset"

FIDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

# Feature block index definitions
CSPPH_WIT_COLS = [
    "tau_cw",
    "joint_gap",
    "rmsd_shell",
    "min_tau_10",
    "mean_tau_10",
    "v_05",
    "v_10",
    "v_20",
    "vk3_10",
    "vk3_20",
    "c2_nv",
    "c2_ne",
    "c2_ntri",
    "c2_gap50",
    "c2_gap90",
    "c2_gapmax",
    "triangle_support_delta",
    "triangle_support_sum",
]
JOINT_ONLY_COLS = [
    "tau_cw",
    "joint_gap",
    "c2_gap50",
    "c2_gap90",
    "c2_gapmax",
    "triangle_support_delta",
    "triangle_support_sum",
]
ANG_STEREO_COLS = [
    "his_db_mean",
    "his_db_max",
    "his_dp_mean",
    "his_dp_max",
    "his_oc_min",
    "cys_dev_mean",
    "coo_dev_mean",
    "vec_balance",
    "tet_dev_mean",
    "min_pair_ang",
]
VOTE_COLS = ["v_05", "v_10", "v_20", "vk3_10", "vk3_20", "min_tau_10", "mean_tau_10"]


def _path_of(split, pid):
    if split in ("ion_train", "ion_val", "holdout32"):
        return ION / f"{pid}.cif.gz"
    if split == "m3d_train":
        return DATA / f"zinc/metal3d_assemblies_train/{pid}.cif.gz"
    if split == "m3d_val":
        return DATA / f"zinc/metal3d_assemblies_val/{pid}.cif.gz"
    return TESTSET / f"{pid}.pdb"


def _compute_topo_for_rec(args):
    """Compute five filtrations, pairwise distance statistics and donor centroids
    for all candidates in one structure."""
    split, pid, pts = args
    if len(pts) == 0:
        return (split, pid, np.zeros((0, 48), np.float32), np.zeros((0, 3), np.float64))
    path = _path_of(split, pid)
    atoms, _ = read_protein_assembly(path)
    don_xyz = np.array([a["xyz"] for a in atoms if a["elem"] in ("N", "O", "S")], dtype=np.float64)
    if len(don_xyz) < 4:
        return (split, pid, np.zeros((len(pts), 48), np.float32), pts.copy())

    dtree = cKDTree(don_xyz)
    clouds = []
    centroids = []
    distance_stats = []
    for p in pts:
        dists, idxs = dtree.query(p, k=4)
        cl = don_xyz[idxs]
        clouds.append(cl)
        near3 = dtree.query_ball_point(p, 3.0)
        centroids.append(don_xyz[near3].mean(axis=0) if len(near3) else cl.mean(axis=0))

        # Edge and two-step distance statistics on 8 nearest polar/donor atoms (8 features)
        k8 = min(8, len(don_xyz))
        _, idx8 = dtree.query(p, k=k8)
        P8 = don_xyz[idx8]
        D8 = np.linalg.norm(P8[:, None, :] - P8[None, :, :], axis=2)
        off = D8[np.triu_indices(k8, 1)]
        e_45 = off[off <= 4.5]
        # Pairwise wedge births max(d_ij, d_jk) without common witness
        w_births = []
        for j in range(k8):
            nbr = np.where((D8[j] > 1e-3) & (D8[j] <= 4.5))[0]
            for a in range(len(nbr)):
                for b in range(a + 1, len(nbr)):
                    w_births.append(max(D8[nbr[a], j], D8[j, nbr[b]]))
        wb = np.asarray(w_births, dtype=np.float32) if w_births else np.zeros(1, np.float32)
        distance_stats.append(
            [
                float(len(e_45)),
                float(np.min(off)) if len(off) else 9.9,
                float(np.mean(e_45)) if len(e_45) else 9.9,
                float(len(w_births)),
                float(np.min(wb)),
                float(np.median(wb)),
                float(np.quantile(wb, 0.90)),
                float(np.max(wb)),
            ]
        )

    tf5 = topo5_features(
        np.asarray(clouds, dtype=np.float64), np.asarray(pts, dtype=np.float64)
    )  # (N, 5, 8)
    tf_flat = tf5.reshape(len(pts), 40).astype(np.float32)
    tf_all = np.hstack(
        [np.nan_to_num(tf_flat, nan=0.0), np.asarray(distance_stats, dtype=np.float32)]
    )  # (N, 48)
    return (split, pid, tf_all, np.asarray(centroids, dtype=np.float64))


def greedy_nms(pts, probs, cutoff, radius=1.5):
    if len(pts) == 0:
        return np.zeros((0, 3))
    order = np.argsort(-probs)
    keep = []
    taken = np.zeros(len(pts), dtype=bool)
    for i in order:
        if taken[i] or probs[i] < cutoff:
            continue
        keep.append(i)
        taken |= np.linalg.norm(pts - pts[i], axis=1) < radius
    return pts[keep] if keep else np.zeros((0, 3))


def run_variant(
    name,
    by_split,
    topo_map,
    col_mask=None,
    extra_topo_slice=None,
    filter_fn=None,
    use_motif=True,
    use_centroid_nms=False,
):
    def transform_recs(recs):
        out = []
        for r in recs:
            pts = r["pts"]
            X = r["feats"]
            motifs = r["motifs"]
            tf_all, cents = topo_map[(r["split"], r["pid"])]
            if use_centroid_nms and len(pts):
                pts = cents
            if filter_fn is not None and len(pts):
                m = filter_fn(X)
                pts = pts[m]
                X = X[m]
                motifs = [motifs[i] for i in np.where(m)[0]]
                tf_all = tf_all[m]
            parts = []
            if col_mask is not None and len(col_mask) > 0:
                parts.append(X[:, col_mask] if len(X) else np.zeros((0, len(col_mask)), np.float32))
            if extra_topo_slice is not None:
                a, b = extra_topo_slice
                parts.append(tf_all[:, a:b] if len(tf_all) else np.zeros((0, b - a), np.float32))
            X_new = np.hstack(parts) if parts else np.zeros((len(pts), 1), np.float32)
            m_new = motifs if use_motif else ["NONE"] * len(motifs)
            out.append(
                {
                    "split": r["split"],
                    "pid": r["pid"],
                    "pts": pts,
                    "feats": X_new,
                    "motifs": m_new,
                    "tr_all": r["tr_all"],
                    "tr_2": r["tr_2"],
                    "tr_3": r["tr_3"],
                }
            )
        return out

    tr = transform_recs(by_split["ion_train"] + by_split["m3d_train"])
    va_all = transform_recs(by_split["m3d_val"] + by_split["ion_val"])
    va_ion = transform_recs(by_split["ion_val"])
    te59 = transform_recs(by_split["test59"])
    fr32 = transform_recs(by_split["holdout32"])

    X5, m5, y5 = build_training_arrays(tr, target_key="tr_2", pos_r=1.55, neg_r=4.50)
    X3, m3, y3 = build_training_arrays(tr, target_key="tr_3", pos_r=1.25, neg_r=4.00)
    sc5 = EnsembleScorer(seeds=(0, 1, 2)).fit(X5, m5, y5)
    sc3 = EnsembleScorer(seeds=(0, 1, 2)).fit(X3, m3, y3)

    def pred_raw(recs, w3):
        res = {}
        for r in recs:
            if len(r["pts"]) == 0:
                res[r["pid"]] = (r["pts"], np.zeros(0))
            else:
                p = (1.0 - w3) * sc5.predict_proba(
                    r["feats"], r["motifs"]
                ) + w3 * sc3.predict_proba(r["feats"], r["motifs"])
                res[r["pid"]] = (r["pts"], p)
        return res

    def sel_fn(pts, sc, th, cr):
        return (
            greedy_nms(pts, sc, th, radius=1.5)
            if use_centroid_nms
            else consolidate_predictions(pts, sc, th, cr)[0]
        )

    th_grid = np.concatenate([np.linspace(0.10, 0.90, 41), np.linspace(0.91, 0.99, 17)])

    # Val select for Metal3D 5A HighSpec (P >= 0.935 fallback to max F1)
    vt_all = {r["pid"]: r["tr_all"] for r in va_all}
    best_hp = (-1.0, None)
    best_any = (-1.0, None)
    vraw5 = pred_raw(va_all, w3=0.50)
    for cr in (2.5, 3.0):
        for th in th_grid:
            pdict = {pid: sel_fn(vraw5[pid][0], vraw5[pid][1], th, cr) for pid in vt_all}
            m = evaluate_m3d_official(pdict, vt_all, 5.0)
            if m["F1"] > best_any[0]:
                best_any = (m["F1"], (cr, float(th)))
            if m["P"] >= 0.935 and m["F1"] > best_hp[0]:
                best_hp = (m["F1"], (cr, float(th)))
    cr5, th5 = best_hp[1] if best_hp[1] is not None else best_any[1]

    # Val select for ZincSight 2A
    vt_3 = {r["pid"]: r["tr_3"] for r in va_all}
    vraw3 = pred_raw(va_all, w3=1.0)
    best_zs = (-1.0, (2.5, 0.5))
    for cr in (2.5, 3.0):
        for th in th_grid:
            pdict = {pid: sel_fn(vraw3[pid][0], vraw3[pid][1], th, cr) for pid in vt_3}
            m = evaluate_m3d_official(pdict, vt_3, 2.0)
            if m["F1"] > best_zs[0]:
                best_zs = (m["F1"], (cr, float(th)))
    cr2, th2 = best_zs[1]

    # Val select for holdout 1A Hungarian
    vt_ion = {r["pid"]: r["tr_all"] for r in va_ion}
    vraw_i = pred_raw(va_ion, w3=0.70)
    best_fr = (-1.0, (2.5, 0.5))
    for cr in (2.5, 3.0):
        for th in th_grid:
            pdict = {pid: sel_fn(vraw_i[pid][0], vraw_i[pid][1], th, cr) for pid in vt_ion}
            m = evaluate_hungarian_1to1(pdict, vt_ion, 1.0)
            if m["F1"] > best_fr[0]:
                best_fr = (m["F1"], (cr, float(th)))
    crf, thf = best_fr[1]

    # Test evaluation
    t59_all = {r["pid"]: r["tr_all"] for r in te59}
    t59_3 = {r["pid"]: r["tr_3"] for r in te59}
    traw5 = pred_raw(te59, w3=0.50)
    traw3 = pred_raw(te59, w3=1.0)
    p_m3d = {pid: sel_fn(traw5[pid][0], traw5[pid][1], th5, cr5) for pid in t59_all}
    p_zs = {pid: sel_fn(traw3[pid][0], traw3[pid][1], th2, cr2) for pid in t59_3}
    pr2_s, _ = evaluate_pr_auc_sitewise(traw3, t59_3, 2.0, cluster_radius=cr2)

    fr_t = {r["pid"]: r["tr_all"] for r in fr32}
    fraw = pred_raw(fr32, w3=0.70)
    p_fr = {pid: sel_fn(fraw[pid][0], fraw[pid][1], thf, crf) for pid in fr_t}

    m_189 = evaluate_m3d_official(p_m3d, t59_all, 5.0)
    m_86 = evaluate_m3d_official(p_zs, t59_3, 2.0)
    m_fr = evaluate_hungarian_1to1(p_fr, fr_t, 1.0)

    row = {
        "variant": name,
        "M3D_189_TP": m_189["TP"],
        "M3D_189_FP": m_189["FP"],
        "M3D_189_P": m_189["P"],
        "M3D_189_R": m_189["R"],
        "M3D_189_F1": m_189["F1"],
        "M3D_189_MAD": m_189["MAD_mean"],
        "ZS_86_2A_TP": m_86["TP"],
        "ZS_86_2A_FP": m_86["FP"],
        "ZS_86_2A_P": m_86["P"],
        "ZS_86_2A_R": m_86["R"],
        "ZS_86_2A_F1": m_86["F1"],
        "ZS_86_2A_MAD": m_86["MAD_mean"],
        "ZS_86_2A_PRAUC": pr2_s,
        "Holdout32_1A_P": m_fr["P"],
        "Holdout32_1A_R": m_fr["R"],
        "Holdout32_1A_F1": m_fr["F1"],
        "Holdout32_1A_MedErr": m_fr["median_error_A"],
    }
    print(row, flush=True)
    return row


def main():
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    from study_splits import check_cache

    with (WORK / "data/featurized_cache.pkl").open("rb") as source:
        by_split = pickle.load(source)
    check_cache(by_split)
    topo_cache = WORK / "data/topo_controls_cache.pkl"
    if topo_cache.exists():
        topo_map = pickle.load(open(topo_cache, "rb"))
    else:
        t0 = time.time()
        tasks = []
        for sp, recs in by_split.items():
            for r in recs:
                tasks.append((r["split"], r["pid"], r["pts"]))
        topo_map = {}
        with Pool(int(os.environ.get("NPROC", "24"))) as pool:
            for sp, pid, tf, cents in pool.imap_unordered(_compute_topo_for_rec, tasks):
                topo_map[(sp, pid)] = (tf, cents)
        pickle.dump(topo_map, open(topo_cache, "wb"))
        print(
            f"Computed six descriptor controls on {len(tasks)} structures in {time.time() - t0:.1f}s",
            flush=True,
        )

    all_idx = list(range(len(FEATURE_NAMES)))
    no_joint_idx = [i for i in all_idx if FEATURE_NAMES[i] not in JOINT_ONLY_COLS]
    no_votes_idx = [i for i in all_idx if FEATURE_NAMES[i] not in VOTE_COLS]
    no_stereo_idx = [i for i in all_idx if FEATURE_NAMES[i] not in ANG_STEREO_COLS]
    geom_only_idx = [i for i in all_idx if FEATURE_NAMES[i] not in CSPPH_WIT_COLS]

    abl_rows = [
        run_variant("GLMYgeo", by_split, topo_map, col_mask=all_idx),
        run_variant(
            "Without joint-support and local gap features",
            by_split,
            topo_map,
            col_mask=no_joint_idx,
        ),
        run_variant(
            "Without flips and bidentate alternatives",
            by_split,
            topo_map,
            col_mask=all_idx,
            filter_fn=lambda X: (X[:, FIDX["n_flip"]] == 0) & (X[:, FIDX["n_bident"]] == 0),
        ),
        run_variant(
            "At least three initial ligands",
            by_split,
            topo_map,
            col_mask=all_idx,
            filter_fn=lambda X: X[:, FIDX["k_init"]] >= 3,
        ),
        run_variant(
            "Ligand centroid with alternative consolidation",
            by_split,
            topo_map,
            col_mask=no_votes_idx,
            use_centroid_nms=True,
        ),
        run_variant("Without angular terms", by_split, topo_map, col_mask=no_stereo_idx),
        run_variant(
            "Without motif propensity", by_split, topo_map, col_mask=all_idx, use_motif=False
        ),
        run_variant("Pocket geometry", by_split, topo_map, col_mask=geom_only_idx),
    ]
    pd.DataFrame(abl_rows).to_csv(WORK / "results/ablation_table.csv", index=False)

    topo_names = list(TOPO5_METHODS) + ["edge_and_two_step_distances"]
    topo_rows = [abl_rows[0]]
    for ti, tname in enumerate(topo_names):
        sl = (ti * 8, (ti + 1) * 8)
        topo_rows.append(
            run_variant(
                tname, by_split, topo_map, col_mask=[], extra_topo_slice=sl, use_motif=False
            )
        )
    pd.DataFrame(topo_rows).to_csv(WORK / "results/topology_controls.csv", index=False)


if __name__ == "__main__":
    main()
