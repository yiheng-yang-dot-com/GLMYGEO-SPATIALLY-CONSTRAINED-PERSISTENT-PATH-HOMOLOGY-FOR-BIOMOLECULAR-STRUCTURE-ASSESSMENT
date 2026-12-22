#!/usr/bin/env python3
"""Fixed-budget docking comparisons on the 47 outer folds.

Each trained variant uses two seeds and up to 160 features. Training uses
bound structures for the bound task and pooled structures for unbound.
These comparisons describe complete scoring procedures. The paired
diversification and consensus removals come directly from docking_ranker.
Usage: docking_ablations.py START_TARGET_IDX END_TARGET_IDX (end exclusive).
"""

import argparse
import os
from multiprocessing import get_context

import docking_ranker as ranker
import numpy as np
import pandas as pd

TOPOLOGY_METHODS = ("rips", "cech", "alpha", "dowker", "radial_lower_star", "ordinary_glmy")


def build_variant_colsets(df):
    """Pair each ordered feature list with its contact-voting rule."""
    columns = ranker.get_feature_cols(df)
    paths = [
        c
        for c in columns
        if c.replace("__rk", "").replace("__rel", "").startswith(ranker.CSPPH_PREFIXES)
    ]
    filtration = [c for c in columns if c.startswith("c2_")]
    witness_contacts = [c for c in columns if c.startswith("wc_W")]
    pair_contacts = [c for c in columns if c.startswith("wc_C") or c == "wc_n_C"]
    physics = [c for c in columns if c.startswith("ph_")]
    independent = [c for c in physics if "w2" not in c and "w3" not in c and "cw_" not in c]
    geometry = [
        c for c in columns if c.startswith(("patch_", "path_count_", "path_geom_", "pathchem_"))
    ]
    separate = [c for c in filtration if "dif_" not in c and "gap" not in c]
    edge = [c for c in filtration if c.startswith(("c2_pw_", "c2_n_"))]

    variants = {
        "w/o CW-PW Diff & Gap Blocks": (
            paths + separate + witness_contacts + physics + geometry,
            "cw",
        ),
        "Pairwise Contact Jury Replacement": (
            paths + filtration + pair_contacts + physics + geometry,
            "pw_c",
        ),
        "Pairwise Filtration Only (No CW)": (edge + pair_contacts + independent + geometry, "pw_c"),
        "CS-PPH Only (No Trad/Phys)": (paths + filtration + witness_contacts, "cw"),
        "Traditional + Physics Only (No CS-PPH)": (independent + geometry, "none"),
    }
    for method in TOPOLOGY_METHODS:
        features = [c for c in df.columns if c.startswith(f"topo_{method}_")]
        variants[f"Topo+{method}_Alone"] = (features, "none")
    return variants


def jury_pw_contact(sids_df, rank_vectors, sim_pack, slices=(5, 8, 12, 16, 20)):
    sid_to_idx = {s: i for i, s in enumerate(sim_pack["sids"])}
    perm = [sid_to_idx.get(s, -1) for s in sids_df]
    if any(p < 0 for p in perm):
        return np.mean(rank_vectors, axis=0)
    idx = np.asarray(perm, dtype=int)
    S = sim_pack["S_C"][np.ix_(idx, idx)]
    np.fill_diagonal(S, 1.0)
    profs = []
    for rv in rank_vectors:
        order = np.argsort(-rv)
        for L in slices:
            profs.append(S[:, order[: min(L, len(order))]].mean(axis=1))
    M = np.sort(np.vstack(profs), axis=0)[::-1]
    return 0.55 * M[0] + 0.45 * M[:3].mean(axis=0)


_DF = None
_VARS = None
_SIMS = None


def run_one_target(target):
    df = _DF
    variants = _VARS
    sims = _SIMS
    tr_all = df[df["target"] != target].reset_index(drop=True)
    te_all = df[df["target"] == target].reset_index(drop=True)

    rows = []
    for vname, (vcols, jmode) in variants.items():
        vcols = [c for c in vcols if c in df.columns]
        if not vcols:
            continue
        for mode in ("bound", "unbound"):
            tr_m = tr_all[tr_all["mode"] == mode].reset_index(drop=True)
            te_m = te_all[te_all["mode"] == mode].reset_index(drop=True)
            fit_src = tr_m if mode == "bound" else tr_all
            sel = ranker.spearman_select(fit_src, vcols, min(160, len(vcols)))
            if not sel:
                sel = vcols[: min(80, len(vcols))]
            hp = ranker.fit_multiview_heads(fit_src, te_m, sel, seeds=(0, 1))
            rv = [ranker.pct_rank(v) for v in hp.values()]
            ml_s = np.mean(rv, axis=0)
            if jmode == "cw":
                cfg = ranker.JURY_CANDIDATE_CFGS[2 if mode == "bound" else 4]
                sc = ranker.score_pool_candidates(te_m, hp, sims[(mode, target)], cfg)
            elif jmode == "pw_c":
                js = jury_pw_contact(te_m["structure_id"].values, rv, sims[(mode, target)])
                sc = 0.35 * ml_s + 0.65 * ranker.pct_rank(js)
            else:
                sc = ml_s

            sub = te_m[
                ["structure_id", "target", "mode", "label_ligand_rmsd", "label_cadscore"]
            ].copy()
            sub["variant"] = vname
            sub["score"] = sc
            rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def main():
    global _DF, _VARS, _SIMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= 47:
        parser.error("Expected a half-open target range within 0..47")
    destination = ranker.RUN / "abl_folds"
    destination.mkdir(parents=True, exist_ok=True)

    # The full table starts with data/norm.parquet, including all topology columns.
    df = ranker.load_full_pd_table()
    _VARS = build_variant_colsets(df)
    if os.environ.get("CSW_REUSE_CONTROLS"):
        _VARS = {
            name: spec for name, spec in _VARS.items() if any(c.startswith("c2_") for c in spec[0])
        }
    all_needed = sorted({c for vc, _ in _VARS.values() for c in vc if c in df.columns})
    _DF = df[
        ["structure_id", "target", "mode", "label_ligand_rmsd", "label_cadscore"] + all_needed
    ].copy()
    _SIMS = ranker.load_all_sim_matrices()

    targets = sorted(_DF["target"].unique())[args.start : args.stop]
    todo = [t for t in targets if not (destination / f"abl_{t}.parquet").exists()]
    if not todo:
        print("All requested target folds are already present.", flush=True)
        return
    workers = min(len(todo), int(os.environ.get("NPROC", "6")))
    with get_context("fork").Pool(workers) as pool:
        for res in pool.imap_unordered(run_one_target, todo):
            t = res["target"].iloc[0]
            res.to_parquet(destination / f"abl_{t}.parquet", index=False)
            print(f"Finished comparisons for {t}", flush=True)


if __name__ == "__main__":
    main()
