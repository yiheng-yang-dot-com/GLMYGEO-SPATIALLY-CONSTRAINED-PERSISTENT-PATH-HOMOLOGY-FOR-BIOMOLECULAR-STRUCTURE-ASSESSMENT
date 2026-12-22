"""Refit fixed-budget feature comparisons without pose voting or diversification."""

import argparse
import os
from multiprocessing import get_context

import docking_ablations as ablations
import docking_ranker as ranker
import numpy as np
import pandas as pd


def feature_sets(frame):
    variants = ablations.build_variant_colsets(frame)
    edge = variants["Pairwise Filtration Only (No CW)"][0]
    h1 = [c for c in ranker.get_feature_cols(frame) if c.startswith(("c2_cw_h1_", "c2_dif_h1_"))]
    curves = [
        c
        for c in ranker.get_feature_cols(frame)
        if c.startswith(("c2_cw_b1_", "c2_dif_b1_", "c2_dif_totpers"))
    ]
    conventional = variants["Traditional + Physics Only (No CS-PPH)"][0]
    if not h1 or not curves:
        raise ValueError("No common-witness H1 features")
    return {
        "conventional": conventional,
        "physics": [c for c in conventional if c.startswith("ph_")],
        "edge": edge,
        "edge_plus_witness_h1": edge + h1,
        "edge_plus_witness_curves": edge + h1 + curves,
        "descriptors": variants["CS-PPH Only (No Trad/Phys)"][0],
    }


def fit_target(target):
    # The forked workers share the read-only input table. Exclude the target
    # in both partner conditions before the supervised feature screen.
    others = table.loc[table["target"] != target]
    held_out = table.loc[table["target"] == target]
    results = []
    for mode in ("bound", "unbound"):
        train = others.loc[others["mode"] == mode] if mode == "bound" else others
        test = held_out.loc[held_out["mode"] == mode]
        if train.target.nunique() != 46 or len(test) != 200 or not test.structure_id.is_unique:
            raise ValueError(f"Incomplete target split for {mode} {target}")
        scores = test[["structure_id", "target", "mode"]].copy()
        for name, candidates in sets.items():
            selected = ranker.spearman_select(train, candidates, min(160, len(candidates)))
            if not selected:
                raise ValueError(f"No features for {name}")
            heads = ranker.fit_multiview_heads(train, test, selected, seeds=(0, 1))
            scores[name] = np.mean([ranker.pct_rank(v) for v in heads.values()], axis=0)
            scores[name + "_features"] = len(selected)
            if name.startswith("edge_plus_witness_"):
                scores[name + "_added"] = sum(c not in edge_set for c in selected)
        results.append(scores)
    pd.concat(results, ignore_index=True).to_parquet(destination / f"{target}.parquet", index=False)
    return target


def main():
    global table, sets, destination, edge_set
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=int, nargs="?", default=0)
    parser.add_argument("stop", type=int, nargs="?", default=47)
    parser.add_argument("--families", nargs="+", help="Optional subset of comparisons")
    parser.add_argument("--output", default="matched_folds")
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= 47:
        parser.error("Expected a half-open target range within 0..47")
    destination = ranker.RUN / args.output
    destination.mkdir(parents=True, exist_ok=True)
    table = ranker.load_full_pd_table()
    sets = feature_sets(table)
    edge_set = set(sets["edge"])
    if args.families:
        sets = {key: sets[key] for key in args.families}
    cols = sorted({c for subset in sets.values() for c in subset})
    metadata = ["structure_id", "mode", "target", "label_ligand_rmsd", "label_cadscore"]
    table = table[metadata + cols].copy()
    targets = sorted(table.target.unique())[args.start : args.stop]
    print("Targets", args.start, args.stop, targets, flush=True)
    print("Candidate counts", {name: len(x) for name, x in sets.items()}, flush=True)
    workers = min(len(targets), int(os.environ.get("NPROC", 1)))
    with get_context("fork").Pool(workers) as pool:
        for name in pool.imap_unordered(fit_target, targets):
            print("Finished", name, flush=True)


if __name__ == "__main__":
    main()
