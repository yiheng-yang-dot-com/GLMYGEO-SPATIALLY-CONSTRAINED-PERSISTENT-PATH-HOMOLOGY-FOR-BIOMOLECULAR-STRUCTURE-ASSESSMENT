"""Merge disjoint incremental H1 updates in the manifest's original order.

Each exception must have a fresh single-structure feature table in --recomputed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def merge(manifest, parts, output, recomputed=None, original=None):
    expected = [s.split("\t")[0] for s in manifest.read_text().splitlines() if s]
    logs = sorted(parts.glob("part-*.csv"))
    if not logs:
        raise FileNotFoundError(f"No completed parts in {parts}")
    audit = pd.concat(
        [pd.read_csv(p, dtype={"structure_id": str}, keep_default_na=False) for p in logs]
    ).sort_values("index")
    if (
        audit["index"].tolist() != list(range(len(expected)))
        or audit["structure_id"].tolist() != expected
        or len(set(expected)) != len(expected)
    ):
        raise ValueError("Source ranges or IDs do not match the manifest")
    updates = pd.concat(
        [pd.read_parquet(p.with_suffix(".parquet")) for p in logs], ignore_index=True
    )
    replays = audit.loc[audit.error != "", "structure_id"].tolist()
    if replays and not recomputed:
        raise ValueError(f"Recompute these structures from coordinates: {replays}")
    audit["calculation"] = "cache_replay"
    fills = []
    for sid in replays:
        frame = pd.read_parquet(recomputed / f"{sid}.parquet")
        if frame.structure_id.tolist() != [sid]:
            raise ValueError(f"Unexpected identifier for {sid}")
        fills.append(frame[updates.columns])
        mask = audit.structure_id == sid
        audit.loc[mask, "calculation"] = "coordinate_recalculation"
        audit.loc[mask, "seconds"] = np.nan
        if original is not None:
            old = pq.ParquetFile(original / f"{sid}.parquet").read().to_pylist()
            if len(old) != 1 or old[0]["structure_id"] != sid:
                raise ValueError(f"Original record disagrees for {sid}")
            for tag in ("pw", "cw"):
                cols = [k for k in updates.columns if k.startswith(f"c2_{tag}_")]
                difference = {k: frame.iloc[0][k] - old[0][k] for k in cols}
                audit.loc[mask, tag + "_delta"] = difference[f"c2_{tag}_h1_totpers"]
                audit.loc[mask, tag + "_changed"] = any(abs(v) > 1e-8 for v in difference.values())
    if fills:
        updates = pd.concat([updates] + fills, ignore_index=True)
    updates = updates.set_index("structure_id", verify_integrity=True)
    if set(updates.index) != set(expected) or not np.isfinite(updates.values).all():
        raise ValueError("Incomplete or invalid update table")
    audit.drop(columns="error").to_csv(output.with_suffix(".csv"), index=False)
    tmp = output.with_suffix(".partial")
    updates.loc[expected].reset_index().to_parquet(tmp, index=False)
    tmp.replace(output)
    print(output.name, updates.shape, "fresh", len(replays))
    for tag in ("pw", "cw"):
        ok = audit[audit.error == ""]
        print(
            tag,
            "cache replays with new columns",
            (ok[tag + "_added"].astype(float) > 0).sum(),
            "changed",
            (audit[tag + "_changed"].astype(str) == "True").sum(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("parts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recomputed", type=Path)
    parser.add_argument(
        "--original", type=Path, help="Original feature directory for fallback deltas"
    )
    args = parser.parse_args()
    merge(args.manifest, args.parts, args.output, args.recomputed, args.original)
