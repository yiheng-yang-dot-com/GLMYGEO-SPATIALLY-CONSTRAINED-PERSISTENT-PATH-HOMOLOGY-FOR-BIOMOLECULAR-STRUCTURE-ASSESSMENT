"""Six alternative topological descriptors used as controls (computed on the same candidate points)."""

"""Persistent homology of five explicit filtered complexes over F2."""
from itertools import combinations

import numpy as np
from numba import njit


METHODS = ("distance_graph", "vietoris_rips", "cech", "dowker", "radial_lower_star")
SIMPLICES = tuple(s for size in (1, 2, 3) for s in combinations(range(4), size))
DIMENSIONS = np.array([len(s) - 1 for s in SIMPLICES])
BOUNDARY = np.array(
    [
        sum(1 << SIMPLICES.index(s[:i] + s[i + 1 :]) for i in range(len(s))) if len(s) > 1 else 0
        for s in SIMPLICES
    ],
    dtype=np.int64,
)
FACETS = np.array([[SIMPLICES.index(s[:i] + s[i + 1 :]) for i in range(3)] for s in SIMPLICES[10:]])
MEMBERS = np.full((14, 3), -1, dtype=np.int64)
for _index, _simplex in enumerate(SIMPLICES):
    MEMBERS[_index, : len(_simplex)] = _simplex


@njit(cache=True)
def summarize(filtration):
    order = np.argsort(filtration, kind="mergesort")
    reduced = np.zeros(14, np.int64)
    pivot_owner = np.full(14, -1, np.int64)
    positions = np.argsort(order)
    born = np.zeros(14, np.bool_)
    output = np.zeros(8, np.float32)
    for idx in range(14):
        simplex = order[idx]
        if not np.isfinite(filtration[simplex]):
            break
        bits = BOUNDARY[simplex]
        column = 0
        for j in range(14):
            if bits & (1 << j):
                column |= 1 << positions[j]
        while column:
            pivot = 0
            bit = column
            while bit > 1:
                bit >>= 1
                pivot += 1
            owner = pivot_owner[pivot]
            if owner < 0:
                pivot_owner[pivot] = idx
                reduced[idx] = column
                break
            column ^= reduced[owner]
        if not column:
            born[idx] = True
    for idx in range(14):
        if not born[idx] or DIMENSIONS[order[idx]] > 1:
            continue
        dim = DIMENSIONS[order[idx]]
        death = pivot_owner[idx]
        if death < 0:
            output[4 * dim + 3] += 1
            continue
        lifetime = filtration[order[death]] - filtration[order[idx]]
        if lifetime > 1e-7:
            output[4 * dim] += 1
            output[4 * dim + 1] += lifetime
            output[4 * dim + 2] = max(output[4 * dim + 2], lifetime)
    return output


@njit(cache=True)
def features(points, probe):
    output = np.empty((len(points), len(METHODS), 8), np.float32)
    for row in range(len(points)):
        cloud = points[row]
        distance = np.zeros((5, 4))
        for i in range(5):
            for j in range(4):
                v = cloud[i] if i < 4 else probe[row]
                distance[i, j] = np.sqrt(np.sum((v - cloud[j]) ** 2))
        births = np.zeros((5, 14))
        for s in range(14):
            size = DIMENSIONS[s] + 1
            a = MEMBERS[s, 0]
            if size == 1:
                births[4, s] = distance[4, a]
            elif size == 2:
                b = MEMBERS[s, 1]
                for method in range(3):
                    births[method, s] = distance[a, b] / 2
                births[4, s] = (
                    max(distance[4, a], distance[4, b]) if distance[a, b] <= 4.0 else np.inf
                )
            else:
                b, c = MEMBERS[s, 1], MEMBERS[s, 2]
                u, v, w = np.sort(np.array([distance[a, b], distance[a, c], distance[b, c]]))
                births[0, s] = np.inf
                births[1, s] = w / 2
                area_factor = (u + v + w) * (u + v - w) * (w + u - v) * (w + v - u)
                births[2, s] = (
                    u * v * w / np.sqrt(area_factor)
                    if w * w < u * u + v * v and area_factor > 0
                    else w / 2
                )
                births[4, s] = max(
                    births[4, FACETS[s - 10, 0]],
                    births[4, FACETS[s - 10, 1]],
                    births[4, FACETS[s - 10, 2]],
                )
            best = np.inf
            for k in range(5):
                worst = 0.0
                for j in range(size):
                    worst = max(worst, distance[k, MEMBERS[s, j]])
                best = min(worst, best)
            births[3, s] = best
        for method in range(5):
            output[row, method] = summarize(births[method])
    return output
