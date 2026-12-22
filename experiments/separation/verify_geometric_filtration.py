"""Verify the two-diamond separation and perturbation bounds."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist

from path_chain_mechanism import BoundarySpan, boundary


def two_diamonds(exchange):
    # The first component has witnesses on three sites. The second has
    # a common site at scale zero. The components are spatially separated.
    supports = [{0, 1}, {0, 2}, {0, 2}, {1, 2}] + [{3}] * 4
    edges = set()
    for offset in (0, 4):
        convergent = (offset == 0) != exchange
        component = (
            [(0, 1), (0, 2), (1, 3), (2, 3)] if convergent else [(0, 1), (0, 2), (3, 1), (3, 2)]
        )
        edges.update((a + offset, b + offset) for a, b in component)
    paths = [(a, b, d) for a, b in sorted(edges) for c, d in sorted(edges) if b == c]
    assert len(paths) == 2 and all(len(set(p)) == 3 for p in paths)
    assert all((p[0], p[2]) not in edges for p in paths)
    assert all(supports[a] & supports[b] for a, b in edges)
    delays = {p: 0.0 if set.intersection(*(supports[i] for i in p)) else 0.75 for p in paths}

    # One cycle per component. The dimension of the allowed boundary image
    # is rank(all columns) minus rank(their forbidden rows).
    def dimensions(t, joint):
        full = BoundarySpan()
        forbidden = BoundarySpan()
        for p in paths:
            if not joint or delays[p] <= t:
                chain = boundary(p)
                full.insert(chain)
                forbidden.insert({e: c for e, c in chain.items() if e not in edges})
        return 2 - len(full.pivots) + len(forbidden.pivots)

    pairwise = [dimensions(t, False) for t in [0, 0.375, 0.75]]
    common = [dimensions(t, True) for t in [0, 0.375, 0.75]]
    return dict(pairwise_h1=pairwise, common_h1=common, paths=paths)


def minimum_expansion(points):
    unique = np.unique(points, axis=0)
    if len(unique) == 2:
        return max(0.0, float(np.linalg.norm(unique[0] - unique[1])) / 2 - 0.25), unique.mean(
            axis=0
        )
    # Independent epigraph optimization with equal initial radii.
    initial = points.mean(axis=0)
    radius = max(np.linalg.norm(initial - p) for p in points)
    fit = minimize(
        lambda y: y[3],
        np.r_[initial, (radius + 0.01) ** 2],
        jac=lambda y: np.array([0.0, 0.0, 0.0, 1.0]),
        bounds=[(None, None)] * 3 + [(0, None)],
        constraints=[
            {
                "type": "ineq",
                "fun": lambda y: y[3] - np.sum((points - y[:3]) ** 2, axis=1),
                "jac": lambda y: np.c_[2 * (points - y[:3]), np.ones(len(points))],
            }
        ],
        method="SLSQP",
        options={"ftol": 1e-10, "maxiter": 300},
    )
    if (
        not fit.success
        or np.min(np.sqrt(max(0.0, fit.x[3])) - np.linalg.norm(points - fit.x[:3], axis=1)) < -1e-8
    ):
        raise ValueError(fit.message)
    return float(max(0.0, np.sqrt(max(0.0, fit.x[3])) - 0.25)), fit.x[:3]


def geometry():
    rng = np.random.default_rng(301)
    # A cell lists the interchangeable sites of one patch.
    sites = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, np.sqrt(3), 0.0]])
    alternatives = [(0, 1), (0, 2), (1, 2)]

    def births(points):
        selections = list(product(*alternatives))
        candidates = [minimum_expansion(points[list(s)]) for s in selections]
        optimum = min(t for t, _ in candidates)
        # Among tied support selections, use the first in product order.
        index = next(i for i, (t, _) in enumerate(candidates) if t <= optimum + 1e-10)
        joint, center = candidates[index]
        pairwise = max(
            min(max(0.0, np.linalg.norm(points[x] - points[y]) / 2 - 0.25) for x in a for y in b)
            for a, b in combinations(alternatives, 2)
        )
        return joint, pairwise, index, center

    ref = births(sites)
    assert abs(ref[0] - 0.75) < 1e-9 and ref[1] == 0
    rows = []
    for epsilon in (0.01, 0.05, 0.10):
        for repeat in range(12):
            steps = rng.normal(size=sites.shape)
            steps *= (
                epsilon
                * rng.uniform(0.25, 1, (3, 1))
                / np.linalg.norm(steps, axis=1, keepdims=True)
            )
            value = births(sites + steps)
            joint, pair = abs(value[0] - ref[0]), abs(value[1] - ref[1])
            gap = abs((value[0] - value[1]) - (ref[0] - ref[1]))
            assert max(joint, pair) <= epsilon + 1e-8 and gap <= 2 * epsilon + 1e-8
            fixed = list(list(product(*alternatives))[ref[2]])
            t0, x = minimum_expansion(sites[fixed])
            t1, y = minimum_expansion((sites + steps)[fixed])
            displacement = float(np.linalg.norm(x - y))
            delta = epsilon + abs(t1 - t0)
            assert displacement**2 <= 4 * (0.25 + t0) * delta + 2 * delta**2 + 1e-8
            rows.append(
                dict(
                    epsilon=epsilon,
                    trial=repeat,
                    joint_change=joint,
                    pair_change=pair,
                    gap_change=gap,
                    selection_changed=value[2] != ref[2],
                    witness_shift=float(np.linalg.norm(value[3] - ref[3])),
                    fixed_selection_shift=displacement,
                )
            )
    triangle_tau, _ = minimum_expansion(sites)
    assert abs(triangle_tau - (2 / np.sqrt(3) - 0.25)) < 1e-7
    assert triangle_tau + 0.25 <= np.sqrt(3 / 2) * (pdist(sites).max() / 2) + 1e-8
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    first, second = two_diamonds(False), two_diamonds(True)
    assert first["pairwise_h1"] == second["pairwise_h1"] == [1, 1, 1]
    assert first["common_h1"] == [2, 2, 1] and second["common_h1"] == [1, 1, 1]
    args.output.write_text(
        json.dumps(dict(first=first, second=second, perturbations=geometry()), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
