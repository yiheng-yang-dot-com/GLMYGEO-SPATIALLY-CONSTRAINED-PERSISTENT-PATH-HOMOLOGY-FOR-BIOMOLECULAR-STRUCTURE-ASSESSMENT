"""Correctness checks for the CS-PPH engine.

(a) two-diamond separation vs expected results.
(c) tau* / ball solver vs SLSQP brute force on random cases.
"""

import sys, json, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspph import core


def test_two_diamonds():
    first = core.two_diamonds(False)
    second = core.two_diamonds(True)
    ok1 = first["pairwise_h1"] == second["pairwise_h1"] == [1, 1, 1]
    ok2 = first["common_h1"] == [2, 2, 1]
    ok3 = second["common_h1"] == [1, 1, 1]
    print("first ", first)
    print("second", second)
    assert ok1 and ok2 and ok3, (ok1, ok2, ok3)
    print("two_diamonds: PASS")


def _slsqp_support(centers, radii):
    from scipy.optimize import minimize

    centers = np.asarray(centers, float)
    radii = np.asarray(radii, float)
    x0 = np.r_[
        centers.mean(0), max(0.0, max(np.linalg.norm(centers - centers.mean(0), axis=1) - radii))
    ]
    cons = [
        {"type": "ineq", "fun": lambda y, c=c, r=float(r): y[3] + r - np.linalg.norm(y[:3] - c)}
        for c, r in zip(centers, radii)
    ]
    opt = minimize(
        lambda y: float(y[3]),
        x0,
        method="SLSQP",
        bounds=[(None, None)] * 3 + [(0.0, None)],
        constraints=cons,
        options={"maxiter": 300, "ftol": 1e-12},
    )
    return max(0.0, float(opt.x[3]))


def test_solver(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    errs = []
    fails = 0
    for t in range(n):
        k = int(rng.integers(2, 5))  # 2..4 balls
        centers = rng.normal(size=(k, 3)) * rng.uniform(1.0, 4.0)
        radii = rng.uniform(1.3, 1.9, k)
        tau, pt, ok = core.support_balls(centers, radii)
        ref = _slsqp_support(centers, radii)
        if not ok or not np.isfinite(tau):
            fails += 1
            continue
        errs.append(abs(tau - ref))
    errs = np.array(errs)
    print(
        f"solver: {n} cases, fails={fails}, max_err={errs.max():.3e}, "
        f"p99={np.quantile(errs, 0.99):.3e}"
    )
    assert fails == 0
    assert errs.max() < 1e-6
    print("solver: PASS")


def _gf2_rank(cols):
    basis = {}
    for c in cols:
        m = c
        while m:
            p = m.bit_length() - 1
            if p in basis:
                m ^= basis[p]
            else:
                basis[p] = m
                break
    return len(basis)


def test_dense_h1(n_trials=200, seed=1):
    """Independent check of persistence_h1: betti_1(t) via dense GF2 ranks of
    d1 and d2 restricted to elements born <= t must equal the number of
    intervals alive at t."""
    import random

    rng = random.Random(seed)
    for _ in range(n_trials):
        nv = rng.randint(4, 10)
        eset = set()
        while len(eset) < rng.randint(5, min(20, nv * (nv - 1))):
            i, j = rng.randrange(nv), rng.randrange(nv)
            if i != j:
                eset.add((i, j))
        eb = {e: rng.uniform(0, 1.5) for e in eset}
        om2 = core.enumerate_omega2(eset)
        # valid filtration: element born no earlier than its boundary edges
        elems = [(el["bd"], max(rng.uniform(0, 3.0), max(eb[e] for e in el["bd"]))) for el in om2]
        bd_keys = [frozenset(b) for b, _ in elems]
        births = [t for _, t in elems]
        h1i, h1inf = core.persistence_h1(eb, births, bd_keys)
        alive = [(b, d) for b, d in h1i]
        for t in [0.3, 0.7, 1.1, 1.8, 2.5]:
            e_on = [e for e, b in eb.items() if b <= t]
            ecol = [(1 << i) | (1 << j) for i, j in e_on]
            r1 = _gf2_rank(ecol)
            eidx = {e: k for k, e in enumerate(sorted(eb))}
            d2 = []
            for bd, tb in zip(bd_keys, births):
                if tb <= t:
                    m = 0
                    for e in bd:
                        if e in eidx and eb[e] <= t:
                            m |= 1 << eidx[e]
                    d2.append(m)
            r2 = _gf2_rank(d2)
            betti = len(e_on) - r1 - r2
            expect = sum(1 for b, d in alive if b <= t and d > t) + sum(1 for b in h1inf if b <= t)
            assert betti == expect, (t, betti, expect)
    print("dense_h1: PASS")


if __name__ == "__main__":
    test_two_diamonds()
    test_solver()
    test_dense_h1()
    print("ALL PASS")
