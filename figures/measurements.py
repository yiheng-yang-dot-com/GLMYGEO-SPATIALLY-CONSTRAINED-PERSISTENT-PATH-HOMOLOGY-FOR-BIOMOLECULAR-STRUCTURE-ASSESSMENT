"""Compute the normalized first-homology gap from the molecular tables."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "filtration"


def curves():
    rows = []
    for dataset in ("rna", "decoy", "pd"):
        data = pd.read_parquet(ROOT / f"{dataset}.parquet")
        assert data.structure_id.is_unique
        assert data.c2_pw_h1_n.gt(0).all()
        assert data.c2_pw_h1_inf.equals(data.c2_cw_h1_inf)
        assert (data.c2_dif_totpers >= -1e-8).all()
        print(dataset, int((data.c2_dif_totpers > 1e-8).sum()), "positive areas in", len(data))
        for scale in np.arange(0, 3.01, 0.25):
            key = f"b1_{scale:.2f}"
            gap = data["c2_cw_" + key] - data["c2_pw_" + key]
            assert (gap >= 0).all() and (gap == data["c2_dif_" + key]).all()
            q = np.quantile(gap / data.c2_pw_h1_n, [0.25, 0.50, 0.75])
            rows.append([dataset, scale, *q])
    return pd.DataFrame(rows, columns=["dataset", "scale", "lower", "median", "upper"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("kernel.csv"))
    curves().to_csv(parser.parse_args().out, index=False, float_format="%.9g")
