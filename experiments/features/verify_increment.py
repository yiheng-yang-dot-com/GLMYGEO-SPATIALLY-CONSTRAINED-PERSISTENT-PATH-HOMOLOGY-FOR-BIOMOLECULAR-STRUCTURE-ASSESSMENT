"""Compare cache corrections with fresh atom-pair solves and ambient reduction.

Input: a tab-delimited list of dataset, structure_id, coordinate path, feature
directory, and scope ("all" or "pd"). The list may include several datasets.
"""

import argparse
import math
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from update_persistence import core, drv, recover


def ambient_bars(edges, paths, index):
    """Eliminate raw regular boundaries, with missing edges ordered last.

    At scale t the span of active path boundaries is intersected with the
    coordinate space of active edges. Echelon columns with active pivots
    span exactly that intersection, since larger pivots cannot cancel.
    """
    infinity = math.inf
    low = {}
    deaths = {}
    for record in sorted(paths, key=lambda r: r[index]):
        a, b, c = record[2]
        column = {(a, b), (b, c)}
        if a != c:
            column.add((a, c))
        while column:
            pivot = max(column, key=lambda e: (edges.get(e, infinity), e))
            if pivot not in low:
                low[pivot] = column
                if pivot in edges:
                    deaths[pivot] = max(record[index], edges[pivot])
                break
            column ^= low[pivot]
    parent = {}

    def root(v):
        while v in parent:
            v = parent[v]
        return v

    bars = []
    for edge in sorted(edges, key=lambda e: (edges[e], e)):
        u, v = map(root, edge)
        if u != v:
            parent[u] = v
        else:
            bars.append((edges[edge], deaths.get(edge, infinity)))
    return sorted(bars)


def verify(item):
    ds, sid, path, folder, scope = item
    d = Path(folder)
    table = pq.ParquetFile(d / (sid + ".parquet")).read(use_threads=False).to_pylist()[0]
    start = monotonic()
    atoms = drv.parse_atoms(path)
    if scope == "pd":
        atoms = drv.pd_scope(atoms)
    k = 6 if table.get("c2_reduced_scope") else 12
    verts, _, edges, _ = core.build_digraph(atoms, knn=k)
    pos = {a.index: a.xyz for a in atoms}
    elem = {a.index: a.element for a in atoms}
    eb = {e: core.edge_birth(cl, pos, elem) for e, cl in edges.items()}
    capture = {}
    result, note = recover(verts, edges, eb, table, d / "per_vertex" / (sid + ".npz"), capture)
    checkpoint = monotonic()
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
    fresh = []
    cache = {}
    for a, b in edges:
        for c in adj[b]:
            tau, _, _ = core.joint_support_2path(edges[a, b], edges[b, c], pos, elem, cache=cache)
            edge_time = max(eb[a, b], eb[b, c])
            fresh.append((edge_time, max(edge_time, tau), (a, b, c)))
    tau = {p: t for _, t, p in fresh}
    errors = [abs(t - tau[p]) for p, t in capture["times"].items()]
    note.update(
        dataset=ds,
        structure_id=sid,
        vertices=len(verts),
        edges=len(edges),
        scope_recorded="c2_reduced_scope" in table,
        neighbors=k,
        cached_paths=len(errors),
        fresh_paths=len(fresh),
        max_path_error=max(errors, default=0.0),
        cache_seconds=checkpoint - start,
    )
    for j, tag in enumerate(("pw", "cw")):
        ref = ambient_bars(eb, fresh, j)
        got = capture[tag]
        note[tag + "_bars"] = len(ref)
        note[tag + "_match"] = len(ref) == len(got) and np.allclose(got, ref, rtol=0, atol=1e-8)
        note[tag + "_before"] = table["c2_" + tag + "_h1_totpers"]
        note[tag + "_after"] = result["c2_" + tag + "_h1_totpers"]
    note["fresh_seconds"] = monotonic() - checkpoint
    return note


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    rows = [line.split("\t") for line in args.manifest.read_text().splitlines() if line]
    result = []
    with Pool(args.workers) as pool:
        for row in pool.imap_unordered(verify, rows):
            result.append(row)
            print(row, flush=True)
            pd.DataFrame(result).sort_values(["dataset", "structure_id"]).to_csv(
                args.output, index=False
            )
    if not all(r["pw_match"] and r["cw_match"] and r["max_path_error"] <= 1e-8 for r in result):
        raise ValueError("The cached and direct computations differ")


if __name__ == "__main__":
    main()
