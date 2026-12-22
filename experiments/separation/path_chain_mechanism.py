"""Trace directed diamonds against all ambient degree-two boundaries."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from math import isfinite
from pathlib import Path

import pyarrow.parquet as pq


PRIME = 1000003


def add_term(chain, edge, value):
    coefficient = (chain.get(edge, 0) + value) % PRIME
    if coefficient:
        chain[edge] = coefficient
    else:
        chain.pop(edge, None)


def boundary(path):
    chain = {}
    for j in range(3):
        edge = path[:j] + path[j + 1 :]
        if edge[0] != edge[1]:
            add_term(chain, edge, (-1) ** j)
    return chain


class BoundarySpan:
    def __init__(self):
        self.pivots = {}

    def reduce(self, chain):
        chain = chain.copy()
        while chain:
            pivot = max(chain)
            if pivot not in self.pivots:
                break
            coefficient = chain[pivot]
            for edge, value in self.pivots[pivot].items():
                add_term(chain, edge, -coefficient * value)
        return chain

    def insert(self, chain):
        reduced = self.reduce(chain)
        if reduced:
            pivot = max(reduced)
            inverse = pow(reduced[pivot], -1, PRIME)
            self.pivots[pivot] = {edge: value * inverse % PRIME for edge, value in reduced.items()}


def query_spans(paths, tests):
    span = BoundarySpan()
    ranked = sorted((birth, path) for path, birth in paths.items())
    result = {}
    count = 0
    for key, t, cycle in sorted(tests, key=lambda row: row[1]):
        while count < len(ranked) and ranked[count][0] <= t + 1e-10:
            span.insert(boundary(ranked[count][1]))
            count += 1
        result[key] = not span.reduce(cycle)
    return result


def scan(stem, max_checks=12):
    rows = pq.read_table(stem.with_suffix(".complex_paths.parquet")).to_pylist()
    tau_rows = pq.read_table(stem.with_suffix(".tau_table.parquet")).to_pylist()
    tau = {
        tuple(map(int, r["canon"].split(","))): float(r["tau"])
        for r in tau_rows
        if r["tau"] is not None and isfinite(r["tau"])
    }
    graph_edges = {
        (r["u"], r["v"])
        for r in pq.read_table(stem.with_suffix(".complex_edges.parquet")).to_pylist()
        if r["graph"] == "dir"
    }
    active = {
        order: {
            tuple(map(int, r["path"].split(","))): float(r["tau"])
            for r in rows
            if r["graph"] == "dir"
            and r["order"] == order
            and r["valid"]
            and r["tau"] is not None
            and isfinite(r["tau"])
        }
        for order in (1, 2)
    }
    common = active[2]
    pairwise = {}
    for path in common:
        vertices = tuple(sorted(set(path)))
        subfamilies = [(v,) for v in vertices] + list(combinations(vertices, 2))
        pairwise[path] = max(tau[s] for s in subfamilies)
    parallels = defaultdict(list)
    for p in common:
        if len(set(p)) == 3 and (p[0], p[-1]) not in graph_edges:
            parallels[p[0], p[-1]].append(p)
    candidates = []
    for paths in parallels.values():
        for p, q in combinations(sorted(paths), 2):
            edges = (p[:2], p[1:], q[:2], q[1:])
            t = max(pairwise[p], pairwise[q], *(active[1][e] for e in edges))
            death = max(common[p], common[q])
            if death > t + 1e-8:
                cycle = boundary(p)
                for edge, value in boundary(q).items():
                    add_term(cycle, edge, -value)
                candidates.append((death - t, p, q, t, death, cycle))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    selected = candidates[:max_checks]
    tests = [(i, row[3], row[5]) for i, row in enumerate(selected)]
    control = query_spans(pairwise, tests)
    tested = query_spans(common, tests)
    result = []
    for i, (gap, p, q, t, death, _) in enumerate(selected):
        if not control[i]:
            raise AssertionError("Pairwise two-chain should fill the cycle")
        result.append(
            dict(
                paths=[p, q],
                patch_ids=sorted(set(p + q)),
                test_scale=t,
                common_local_fill=death,
                local_fill_gap=gap,
                common_cycle_nonboundary=not tested[i],
            )
        )
    example = next((i for i, row in enumerate(result) if row["common_cycle_nonboundary"]), None)
    if example is not None:
        _, _, _, t, death, cycle = selected[example]
        events = sorted({birth for birth in common.values() if t < birth <= death})
        fills = query_spans(common, [(i, birth, cycle) for i, birth in enumerate(events)])
        result[example]["first_global_death_after_test"] = next(
            birth for i, birth in enumerate(events) if fills[i]
        )
    return dict(
        structure=stem.name,
        directed_edges=len(active[1]),
        directed_two_paths=len(active[2]),
        delayed_local_diamonds=len(candidates),
        checked=len(result),
        globally_distinguished=sum(x["common_cycle_nonboundary"] for x in result),
        examples=result,
    )


def main():
    global PRIME
    p = argparse.ArgumentParser()
    p.add_argument("--field", type=int, choices=(2, 1000003), default=1000003)
    p.add_argument("output", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    PRIME = args.field
    results = []
    for d in args.folders:
        for path in sorted(d.glob("*.complex_paths.parquet")):
            stem = path.with_name(path.name.removesuffix(".complex_paths.parquet"))
            item = scan(stem)
            results.append(item)
            print(
                stem.name,
                item["delayed_local_diamonds"],
                item["globally_distinguished"],
                flush=True,
            )
    args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
