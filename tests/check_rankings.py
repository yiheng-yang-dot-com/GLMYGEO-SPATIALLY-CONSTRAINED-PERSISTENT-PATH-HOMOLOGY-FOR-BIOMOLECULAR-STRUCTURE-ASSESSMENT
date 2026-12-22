"""Check the final tables using the released prediction rows only."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

root = Path(__file__).resolve().parents[1] / "results"
d = root / "docking"
ids = ["mode", "target", "structure_id"]
direct = pd.read_parquet(d / "comparison_ranks.parquet", columns=ids + ["descriptors_rank"])
x = pd.read_csv(d / "predictions.csv").merge(direct, on=ids, validate="one_to_one")
first = pd.read_csv(d / "first_hits.csv").pivot(
    index=["mode", "target"], columns="method", values="first"
)
pairs = json.loads((d / "paired_comparison.json").read_text())
curves = pd.read_csv(d / "topk_curves.csv")
assert len(x) == 18800 and not x.duplicated(["mode", "structure_id"]).any()
for mode, g in x.groupby("mode"):
    assert g.target.nunique() == 47
    methods = {"descriptors_rank": "descriptors", "final_rank": "full", "ftdmp_rank": "ftdmp"}
    for rank in methods:
        assert all(sorted(v[rank]) == list(range(1, 201)) for _, v in g.groupby("target"))
    hits = g[g.label_ligand_rmsd <= 10]
    observed = hits.groupby("target")[list(methods)].min().rename(columns=methods)
    expected = first.loc[mode, list(methods.values())]
    observed = observed.reindex(expected.index)
    pd.testing.assert_frame_equal(observed, expected, check_names=False, check_dtype=False)
    print(f"{mode}: {hits.target.nunique()} of 47 targets have an acceptable pose")
    for k in curves.k:
        a, b = [set(hits.target[hits[r] <= k]) for r in ("final_rank", "ftdmp_rank")]
        assert [len(a), len(b)] == curves.loc[
            curves.k == k, ["cspph_" + mode, "ftdmp_" + mode]
        ].values[0].tolist()
        if k in (1, 5, 10):
            p = binomtest(len(a - b), len(a ^ b)).pvalue
            row = pairs[mode]["pairs_top" + str(k)]
            assert [len(a & b), len(a - b), len(b - a), round(p, 4)] == list(row.values())
            direct_hits = (observed.descriptors <= k).sum()
            print(f"  Top-{k}: direct={direct_hits}, composite={len(a)}, FTDMP={len(b)}")
d = root / "rna"
for f, stats in json.loads((d / "statistics.json").read_text()).items():
    g = pd.read_csv(d / f)
    assert len(g) == stats["n_models"] and g.structure_id.is_unique
    r = g.groupby("target_id")
    z = [abs(spearmanr(v.score_corr, v.label_local_lddt).statistic) for _, v in r]
    best = g.loc[r.score_peak.idxmax(), "label_local_lddt"].mean()
    print(f, np.mean(z), best)
    assert (
        round(np.mean(z), 4) == stats["rho_target_mean"]
        and round(best, 2) == stats["top1_mean_lddt"]
    )
