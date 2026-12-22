"""Update H1 summaries in existing per-structure feature tables.

Run in the same environment, with the same coordinate files and contact
ordering as extraction. Outputs are keyed by structure_id. Merge using one
to one correspondence, replacing columns in place before preprocessing.
"""

import argparse
import math
import os
from pathlib import Path
from multiprocessing import Pool
from time import monotonic

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import compute_cspph_features as drv
from cspph import core


def summarize(eb, n, columns, tag, capture=None):
    bars, inf = core.persistence_h1(eb, [t for t, _ in columns], [bd for _, bd in columns], n)
    if capture is not None:
        capture[tag] = sorted(bars + [(b, math.inf) for b in inf])
    finite = [(a, b) for a, b in bars if np.isfinite(b)]
    durations = [b - a for a, b in finite]
    prefix = f"c2_{tag}_"
    out = {
        prefix + "h1_n": len(finite) + len(inf),
        prefix + "h1_inf": len(inf),
        prefix + "h1_totpers": float(sum(durations)),
        prefix + "h1_maxpers": float(max(durations, default=0)),
    }
    curve = core._betti(finite, core.GRID)
    out.update({prefix + f"b1_{x:.2f}": v for x, v in zip(core.GRID, curve)})
    return out


def recover(verts, edges, eb, table, record, capture=None):
    motifs = core.enumerate_omega2(edges.keys())
    counts = len(verts), len(eb), len(motifs)
    if counts != tuple(table[k] for k in ("c2_n_vertices", "c2_n_edges", "c2_n_o2")):
        raise ValueError("Graph counts differ")
    with np.load(record, allow_pickle=False) as z:
        gaps = {int(k): iter(z[k]) for k in z.files}
    pw, cw = {}, {}
    base = {"pw": [], "cw": []}
    for el in motifs:
        paths = el.get("paths", [el["path"]])
        for p in paths:
            if p not in pw:
                i, j, k = p
                values = [next(gaps[v]) for v in p]
                if min(values) != max(values) or not math.isfinite(values[0]):
                    raise ValueError("Vertex records disagree")
                pw[p] = max(eb[i, j], eb[j, k])
                cw[p] = pw[p] + values[0]
        bd = el["bd"]
        t = max(eb[e] for e in bd)
        base["pw"].append((t, bd))
        base["cw"].append((max(t, *(cw[p] for p in paths)), bd))
    if len(pw) != table["c2_gap_n"] or any(
        next(items, None) is not None for items in gaps.values()
    ):
        raise ValueError("Unused vertex records")

    result = {}
    audit = {}
    if capture is not None:
        capture["times"] = cw
    for tag, times in [("pw", pw), ("cw", cw)]:
        old = summarize(eb, len(verts), base[tag], tag)
        for key, value in old.items():
            if not math.isclose(value, table[key], abs_tol=1e-8, rel_tol=1e-11):
                raise ValueError("Original result differs: " + key)
        extra = core.early_fillings(eb, times)
        current = (
            summarize(eb, len(verts), base[tag] + extra, tag, capture)
            if extra or capture is not None
            else old
        )
        audit[tag + "_added"] = len(extra)
        audit[tag + "_changed"] = any(abs(old[k] - v) > 1e-8 for k, v in current.items())
        audit[tag + "_delta"] = current[f"c2_{tag}_h1_totpers"] - old[f"c2_{tag}_h1_totpers"]
        result.update(current)
    diff = []
    for x in core.GRID:
        value = result[f"c2_cw_b1_{x:.2f}"] - result[f"c2_pw_b1_{x:.2f}"]
        result[f"c2_dif_b1_{x:.2f}"] = value
        diff.append(value)
    result["c2_dif_totpers"] = result["c2_cw_h1_totpers"] - result["c2_pw_h1_totpers"]
    result["c2_dif_b1_l1"] = float(np.abs(diff).sum())
    return result, audit


def one(item):
    index, sid, path, directory, scope = item
    start = monotonic()
    audit = {"index": index, "structure_id": sid}
    try:
        table = (
            pq.ParquetFile(directory / (sid + ".parquet")).read(use_threads=False).to_pylist()[0]
        )
        if table["structure_id"] != sid:
            raise ValueError("Cache ID differs")
        atoms = drv.parse_atoms(path)
        if scope == "pd":
            atoms = drv.pd_scope(atoms)
        k = 6 if table.get("c2_reduced_scope") else 12
        verts, _, edges, _ = core.build_digraph(atoms, knn=k)
        pos = {a.index: a.xyz for a in atoms}
        elem = {a.index: a.element for a in atoms}
        eb = {e: core.edge_birth(cl, pos, elem) for e, cl in edges.items()}
        audit.update(
            vertices=len(verts),
            edges=len(edges),
            neighbors=k,
            scope_recorded="c2_reduced_scope" in table,
        )
        result, note = recover(verts, edges, eb, table, directory / "per_vertex" / (sid + ".npz"))
        audit.update(note)
        result["structure_id"] = sid
        audit["error"] = ""
    except Exception as exc:
        result = None
        audit["error"] = type(exc).__name__ + ": " + str(exc)[:150]
    audit["seconds"] = monotonic() - start
    return result, audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("features", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--scope", choices=("all", "pd"), default="all")
    cli.add_argument("--parts", type=int, default=1)
    cli.add_argument("--part", type=int, default=0)
    cli.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    args = cli.parse_args()
    rows = [line.split("\t") for line in args.manifest.read_text().splitlines() if line]
    if not 0 <= args.part < args.parts or len({s for s, _ in rows}) != len(rows):
        raise ValueError("Invalid partition or duplicate structure identifier")
    lo = len(rows) * args.part // args.parts
    hi = len(rows) * (args.part + 1) // args.parts
    print("Range", lo, hi, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"part-{args.part:03d}"
    todo = [(i, *rows[i], args.features, args.scope) for i in range(lo, hi)]
    results = []
    logs = []
    with Pool(args.workers) as pool:
        for row, audit in pool.imap_unordered(one, todo):
            if row is not None:
                results.append(row)
            elif len(logs) - len(results) < 4:
                print(audit, flush=True)
            logs.append(audit)
            if len(logs) % 50 == 0:
                print(len(logs), len(results), flush=True)
    pd.DataFrame(logs).sort_values("index").to_csv(dest.with_suffix(".csv"), index=False)
    pd.DataFrame(results).to_parquet(dest.with_suffix(".parquet"), index=False)
    print("done", len(results), "failures", len(logs) - len(results), flush=True)


if __name__ == "__main__":
    main()
