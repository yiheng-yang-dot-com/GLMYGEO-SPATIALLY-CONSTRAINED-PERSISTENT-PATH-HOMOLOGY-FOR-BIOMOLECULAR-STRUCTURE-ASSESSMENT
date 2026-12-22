"""Fit the same ranker to each feature family using CASP examples alone."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import rna_ranker as rank
import pandas as pd


def h1_columns(data, rule):
    prefixes = ("c2_" + rule + "_h1_", "c2_" + rule + "_b1_")
    cols = [c for c in data if c.startswith(prefixes) and c.endswith("__per_nt")]
    if len(cols) != 17:
        raise ValueError(cols)
    return cols


def study(data, edition, workers):
    """Both directions retain the published study's cross-edition exclusions."""
    excluded = {
        rank.casp_family(line.split("\t")[0])
        for line in (rank.RUNR / "c16_vs_c15_hits.tsv").read_text().splitlines()
        if line.strip()
    }
    other = "CASP15" if edition == "CASP16" else "CASP16"
    train = data[data.dataset == other]
    if other == "CASP16":
        train = train[~train.target_id.map(rank.casp_family).isin(excluded)]
    train = train.reset_index(drop=True)
    test = data[data.dataset == edition].reset_index(drop=True)
    assert (len(train), len(test)) == ((1623, 6680) if edition == "CASP16" else (5999, 1623))

    edge, common = h1_columns(data, "pw"), h1_columns(data, "cw")
    families = {"edge_H1": edge, "common_H1": common, "both_H1": edge + common}
    configs = rank.build_config_cols(data)
    families["descriptors"] = configs["CS-PPH Only (Single-Model Pure Topology)"][0]
    for name in rank.TOPO_NAMES:
        families[name] = configs[f"Topo+{name}_Alone"][0]

    def fit(cols):
        if not cols or train[cols].isna().all(axis=1).any() or test[cols].isna().all(axis=1).any():
            raise ValueError("Missing representation in matched comparison")
        absolute = [c for c in cols if not c.endswith(("__pz", "__ppct"))]
        global_cols = rank.select_features(train, absolute, 120)
        rank_cols = rank.select_features(train, cols, 160)
        pg, pr, pk = rank.fit_dual_heads(train, test, global_cols, rank_cols, seeds=(0, 1, 2, 3, 4))
        return pg + 0.8 * pr + 1.8 * pk

    out = test[["structure_id", "target_id", "label_local_lddt"]].copy()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, scores in zip(families, pool.map(fit, families.values())):
            out[key] = scores
            print(edition, key, len(families[key]), flush=True)
    out.to_csv(rank.OUT / f"matched_{edition}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", choices=["CASP15", "CASP16"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    data, _ = rank.load_all()
    study(data, args.edition, args.workers)
