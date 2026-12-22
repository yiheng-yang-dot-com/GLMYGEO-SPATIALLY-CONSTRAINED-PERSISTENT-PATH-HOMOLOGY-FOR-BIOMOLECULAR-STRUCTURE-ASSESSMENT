"""Check filtered path homology from forbidden boundary rows, independently of generator choice."""

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import random
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cspph import core
from experiments.separation import path_chain_mechanism as audit


def span(columns, prime, forbidden=frozenset()):
    """Eliminate forbidden rows first. Remaining pivots span the allowed intersection."""
    pivots = {}
    for col in columns:
        v = {k: x % prime for k, x in col.items() if x % prime}
        while v:
            k = max(v, key=lambda e: (e in forbidden, e))
            if k not in pivots:
                s = pow(v[k], -1, prime)
                pivots[k] = {e: x * s % prime for e, x in v.items()}
                break
            factor = v[k]
            for e, x in pivots[k].items():
                y = (v.get(e, 0) - factor * x) % prime
                if y:
                    v[e] = y
                else:
                    v.pop(e, None)
    return [v for k, v in pivots.items() if k not in forbidden]


def regular(p):
    a, b, c = p
    bd = {(a, b): 1, (b, c): 1}
    if a != c:
        bd[a, c] = -1
    return bd


def generated(eb, tau):
    for el in core.enumerate_omega2(eb):
        paths = el.get("paths", [el["path"]])
        if el["kind"] == "dbl":
            a, b, _ = paths[0]
            t = min(tau[a, b, a], tau[b, a, b])
        else:
            t = max(tau[p] for p in paths)
        yield max(t, *(eb[e] for e in el["bd"])), el["bd"]
    yield from core.early_fillings(eb, tau)


def check(eb, tau, counts):
    cols = list(generated(eb, tau))
    iv, unpaired = core.persistence_h1(eb, [x[0] for x in cols], [x[1] for x in cols])
    bars = list(iv) + [(b, float("inf")) for b in unpaired]
    times = sorted({0, *eb.values(), *tau.values()})
    for prime in (2, audit.PRIME):
        cycles = []
        for t in times:
            allowed = {e for e, b in eb.items() if b <= t}
            paths = [p for p, b in tau.items() if b <= t]
            raw = [regular(p) for p in paths]
            forbidden = set().union(*raw) - allowed
            basis = span(raw, prime, forbidden)
            if prime == 2:
                actual = [dict.fromkeys(bd, 1) for b, bd in cols if b <= t]
                assert all(v.keys() <= allowed for v in actual)
                assert len(span(actual, prime)) == len(basis) == len(span(actual + basis, prime))
            else:
                ambient = audit.BoundarySpan()
                for p in paths:
                    ambient.insert(audit.boundary(p))
                assert all(not ambient.reduce(v) for v in basis)
                projected = [
                    {e: x for e, x in v.items() if e in forbidden} for v in ambient.pivots.values()
                ]
                assert len(ambient.pivots) - len(span(projected, prime)) == len(basis)
            incidence = [{u: -1, v: 1} for u, v in allowed]
            cycles.append((t, allowed, len(allowed) - len(span(incidence, prime))))
            counts[f"scales_F{prime}"] += 1
            if prime == 2:
                for s, earlier, zdim in cycles:
                    proj = [{e: x for e, x in v.items() if e not in earlier} for v in basis]
                    # rank H1(s)->H1(t) = dim Z1(s) - dim(B1(t) intersect C1(s)).
                    rank = zdim - len(basis) + len(span(proj, prime))
                    assert rank == sum(b <= s and d > t for b, d in bars), (s, t, rank, bars)
                    counts["inclusion_ranks_F2"] += 1

    return iv, sorted(unpaired)


def check_kernel_area(eb, pw, cw, counts):
    """Integrate the boundary rank difference without pairing finite bars."""
    (left, inf_left), (right, inf_right) = [check(eb, tau, counts) for tau in (pw, cw)]
    assert inf_left == inf_right
    times = sorted({0, *eb.values(), *pw.values(), *cw.values()})
    area = 0
    for i, t in enumerate(times):
        allowed = {e for e, b in eb.items() if b <= t}
        ranks = []
        for tau in (pw, cw):
            raw = [regular(p) for p, birth in tau.items() if birth <= t]
            ranks.append(len(span(raw, 2, set().union(*raw) - allowed)))
        gap = ranks[0] - ranks[1]
        assert gap >= 0
        assert gap == sum(b <= t < d for b, d in right) - sum(b <= t < d for b, d in left)
        if i + 1 < len(times):
            area += gap * (times[i + 1] - t)
        else:
            assert gap == 0
    assert area == sum(d - b for b, d in right) - sum(d - b for b, d in left)
    counts["area_identities"] += 1


def carbon_square():
    """A carbon at each corner, ordered source, intermediates, sink."""
    points = [(0, 0, 0), (3, 0, 0), (0, 3, 0), (3, 3, 0)]
    atoms = [
        core.Atom(i, "C", np.array(x, float), "A", i + 1, "ALA", "CA", "prot")
        for i, x in enumerate(points)
    ]
    vertices, labels, edges, _ = core.build_digraph(atoms)
    assert len(edges) == 6
    features, _, _ = core.compute_features(
        vertices,
        labels,
        edges,
        {a.index: a.xyz for a in atoms},
        {a.index: a.element for a in atoms},
        atoms,
    )
    extra = features["c2_cw_h1_totpers"] - features["c2_pw_h1_totpers"]
    assert abs(extra - (3 * np.sqrt(2) / 2 - 1.70)) < 1e-8
    return float(extra)


def main():
    rng = random.Random(20261220)
    counts = Counter()
    diamond = {(0, 1): 0, (1, 3): 0, (0, 2): 0, (2, 3): 0, (0, 3): 2}
    cases = [
        diamond,
        {**diamond, (0, 4): 0, (4, 3): 1},
        {(0, 1): 0, (1, 0): 0},
        {(0, 1): 0, (2, 1): 0, (2, 3): 0, (0, 3): 0},
        {k: 0 for k in diamond},
    ]
    for _ in range(200):
        n = rng.randint(3, 8)
        edges = [(i, j) for i, j in product(range(n), repeat=2) if i != j]
        cases.append(
            {e: rng.randrange(5) for e in rng.sample(edges, rng.randint(2, min(len(edges), 18)))}
        )
    for eb in cases:
        pw = {(a, b, c): max(eb[a, b], eb[b, c]) for a, b in eb for u, c in eb if b == u}
        cw = {p: b + rng.randrange(4) for p, b in pw.items()}
        for a, b, c in cw:
            if a == c:
                cw[b, a, b] = cw[a, b, c]
        check_kernel_area(eb, pw, cw, counts)
    counts["graphs"] = len(cases)
    counts["square_extra_persistence"] = carbon_square()
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    main()
