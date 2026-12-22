"""Compare the three headline experiments with the deposited individual predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, binomtest

ROOT = Path(__file__).resolve().parents[1] / "results"


def check_rna():
    root = ROOT / "rna"
    summary = pd.read_csv(root / "matched_differences.csv")
    for edition in ("CASP15", "CASP16"):
        df = pd.read_csv(root / f"matched_{edition}.csv")
        paired = []
        for _, d in df.groupby("target_id"):
            pair = [
                abs(spearmanr(d[name], d.label_local_lddt).statistic)
                for name in ("edge_H1", "common_H1")
            ]
            paired.append(pair[1] - pair[0])
        row = summary[(summary.edition == edition) & (summary.model == "common_H1")].iloc[0]
        assert row.wins == np.sum(np.array(paired) > 0) and len(paired) == row.n
        np.testing.assert_allclose(row.gain, np.mean(paired), atol=1e-8)
        print(edition, "mean paired change", row.gain, "wins", row.wins, "of", row.n)


def check_zinc():
    table = pd.read_csv(ROOT / "zinc/holdout_paired.csv")
    assert table[table.radius_A == 1].comparator.nunique() == 7
    assert (table.delta_low <= table.delta_F1).all() and (table.delta_F1 <= table.delta_high).all()
    for row in pd.read_csv(ROOT / "zinc/metal3d_comparison.csv").itertuples():
        np.testing.assert_allclose(row.F1, 2 * row.TP / (2 * row.TP + row.FP + row.FN), atol=1e-8)
    ions = pd.read_csv(ROOT / "zinc/fixed_ions.csv")
    assert not ions.duplicated(["structure", "ion"]).any()
    row = pd.read_csv(ROOT / "zinc/fixed_coordinates.csv").query("rule == 'assignment'").iloc[0]
    assert ions.structure.nunique() == row.structures and len(ions) == row.references
    assert ions.groupby("structure").calls.first().sum() == row.calls
    refined = ions.GLMYgeo_error_A.le(row.radius_A)
    centroid = ions.centroid_error_A.le(row.radius_A)
    assert (refined.sum(), centroid.sum(), (refined & centroid).sum()) == (
        row.GLMYgeo_TP, row.centroid_TP, row.shared_hits
    )
    print(f"Zinc holdout at 1 Å: fitted={refined.sum()}, centroid={centroid.sum()}")


def check_docking():
    root = ROOT / "docking"
    first = pd.read_csv(root / "first_hits.csv").pivot(
        index=["mode", "target"], columns="method", values="first"
    )
    assert first.shape[0] == 94
    for row in pd.read_csv(root / "paired_effects.csv").itertuples():
        good = first.loc[row.mode] <= row.top_k
        a, b = good[row.method], good[row.comparator]
        left, right = (a & ~b).sum(), (b & ~a).sum()
        assert (row.hits, row.comparator_hits, row.method_only, row.comparator_only) == (
            a.sum(),
            b.sum(),
            left,
            right,
        )
        p = binomtest(left, int(left + right)).pvalue if left + right else 1.0
        np.testing.assert_allclose(row.p_exact, p, atol=1e-9)
    print("Paired docking counts and exact tests checked")


if __name__ == "__main__":
    check_rna()
    check_zinc()
    check_docking()
