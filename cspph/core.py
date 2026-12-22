"""Common-witness persistent path homology (CS-PPH), exact up to Omega_2.

H0/H1 of the GLMY path complex depend only on Omega_0, Omega_1, Omega_2.
For a loop-free digraph Omega_2 is spanned by three kinds of element:
  * triangles i->j->k with edge i->k:            d = jk - ik + ij
  * squares   ijl - ikl when i->l is absent at the current scale, d = ij + jl - ik - kl
  * double edges i->j->i:                        d = ji + ij   (project convention)

Filtrations on the SAME complex:
  * PW: element birth = max of its edge births.
  * CW: edge birth = patch birth; 2-path birth = joint support tau* of its
        two patches; triangle birth = max(tau*(ijk), birth(ik));
        square birth = max(tau* of both 2-paths); double edge = tau*(iji).

Joint support tau*: a patch is
a union-valued set of admissible atom-pair alternatives; tau* is the minimum
over one alternative per patch of the weighted smallest-enclosing-ball
support min_x max_i (|x - c_i| - r_i).  Edge (patch) birth mirrors the
the per-contact support max(0, 0.5*(d - r_i - r_j)) minimised over the
patch's atom pairs.

"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "P": 1.80, "S": 1.80, "X": 1.70}


# ---------------------------------------------------------------------------
# Exact weighted 1-center solver.
# ---------------------------------------------------------------------------


def _support_certificate(point, radius, centers, radii, tol=1e-6):
    residual = max(
        (
            max(float(np.linalg.norm(center - point) - atom_radius - radius), 0.0)
            for center, atom_radius in zip(centers, radii)
        ),
        default=0.0,
    )
    if residual > tol:
        return False, 0, float(residual)
    if radius <= tol:
        return True, 0, float(residual)
    active = []
    for index, (center, atom_radius) in enumerate(zip(centers, radii)):
        distance = float(np.linalg.norm(point - center))
        gap = abs(distance - atom_radius - radius)
        if gap <= 5.0 * tol:
            if distance <= tol:
                continue
            active.append((index, (point - center) / distance))
    for size in range(1, min(4, len(active)) + 1):
        for subset in combinations(active, size):
            gradients = np.asarray([item[1] for item in subset], dtype=float).T
            system = np.vstack((gradients, np.ones((1, size), dtype=float)))
            rhs = np.r_[np.zeros(3, dtype=float), 1.0]
            weights, *_ = np.linalg.lstsq(system, rhs, rcond=None)
            stationarity = float(np.linalg.norm(system @ weights - rhs, ord=np.inf))
            if stationarity <= 5e-5 and float(np.min(weights)) >= -5e-5:
                return True, int(size), float(max(residual, stationarity))
    return False, int(min(4, len(active))), float(max(residual, 1.0))


def _active_set_support(centers, radii, tol=2e-6):
    """Solve min_x max_i(|x-c_i|-r_i) in 3-D by active-set enumeration."""
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    n = int(len(centers))
    if n == 0:
        return np.zeros(3), 0.0
    if n == 1:
        return np.array(centers[0], copy=True), 0.0
    trial_points = [np.mean(centers, axis=0)] + [np.array(c, copy=True) for c in centers]
    for point in trial_points:
        violation = float((np.linalg.norm(centers - point, axis=1) - radii).max())
        if violation <= tol:
            return point, 0.0
    best = None
    for size in range(2, min(4, n) + 1):
        for subset in combinations(range(n), size):
            c0 = centers[subset[0]]
            r0 = float(radii[subset[0]])
            A = centers[list(subset[1:])] - c0
            dr = radii[list(subset[1:])] - r0
            q = 0.5 * (
                np.sum(centers[list(subset[1:])] ** 2, axis=1)
                - np.sum(c0**2)
                - (radii[list(subset[1:])] ** 2 - r0**2)
            )
            p_y, *_ = np.linalg.lstsq(A, q - A @ c0, rcond=None)
            v_y, *_ = np.linalg.lstsq(A, -np.asarray(dr, dtype=float), rcond=None)
            p = c0 + p_y
            v = v_y
            rel = p - c0
            qa = float(np.dot(v, v) - 1.0)
            qb = float(2.0 * np.dot(v, rel) - 2.0 * r0)
            qc = float(np.dot(rel, rel) - r0 * r0)
            roots = []
            if abs(qa) <= 1e-12:
                if abs(qb) > 1e-12:
                    roots.append(-qc / qb)
            else:
                disc = qb * qb - 4.0 * qa * qc
                if disc >= -1e-9:
                    s = math.sqrt(max(0.0, disc))
                    roots.extend(((-qb - s) / (2.0 * qa), (-qb + s) / (2.0 * qa)))
            for tau in roots:
                if tau < -tol or not math.isfinite(tau):
                    continue
                tau = max(0.0, float(tau))
                point = p + tau * v
                residual = max(
                    float(np.linalg.norm(point - c) - r - tau) for c, r in zip(centers, radii)
                )
                if residual > tol:
                    continue
                if tau > 0.0:
                    certified, _, _ = _support_certificate(point, tau, centers, radii)
                    if not certified:
                        continue
                if best is None or tau < best[1] - 1e-9:
                    best = (point, tau)
    if best is not None:
        return best
    # Fallback: interior-point projection iterations (catches rare cases the
    # enumeration's certificate rejects).
    point = np.mean(centers, axis=0)
    for _ in range(256):
        viol = np.linalg.norm(centers - point, axis=1) - radii
        if float(viol.max()) <= tol:
            return point, 0.0
        for idx in np.nonzero(viol > 0.0)[0]:
            delta = point - centers[idx]
            distance = float(np.linalg.norm(delta))
            if distance > 1e-14:
                point = centers[idx] + delta * (float(radii[idx]) / distance)
    return best


def support_balls(centers, radii):
    """(tau, point, certified) for the weighted 1-center problem."""
    out = _active_set_support(np.asarray(centers, float), np.asarray(radii, float))
    if out is None:
        return float("inf"), np.zeros(3), False
    return float(out[1]), np.asarray(out[0]), True


def contact_support(ci, ri, cj, rj):
    """Per-contact support: max(0, 0.5*(d - r_i - r_j))."""
    d = float(np.linalg.norm(np.asarray(ci, float) - np.asarray(cj, float)))
    return max(0.0, 0.5 * (d - float(ri) - float(rj)))


# ---------------------------------------------------------------------------
# Digraph construction: vertices = chemical groups; edges = union-valued patches.
# ---------------------------------------------------------------------------


@dataclass
class Atom:
    index: int
    element: str
    xyz: np.ndarray
    chain: str
    resid: int
    resname: str
    name: str
    mol: str  # 'na', 'prot', 'other'
    vertex: int = -1  # chemical-group vertex id


_NA_RESIDUES = {
    "A",
    "C",
    "G",
    "U",
    "T",
    "I",
    "DA",
    "DC",
    "DG",
    "DT",
    "DU",
    "DI",
    "ADE",
    "CYT",
    "GUA",
    "URA",
    "THY",
    "PSU",
}
_BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
_PHOS_ATOMS = {"P", "OP1", "OP2", "O1P", "O2P", "O3'", "O5'", "O3*", "O5*"}
_SUGAR_HINT = {"O4'", "O4*", "O2'", "O2*"}
_CHARGED_RES = {"ASP", "GLU", "LYS", "ARG", "HIS", "HID", "HIE", "HIP"}
_AROMATIC_RES = {"PHE", "TRP", "TYR", "HIS", "HID", "HIE", "HIP"}

CHANNELS = ("polar", "stack", "saltphos", "generic")
CUTOFFS = {"polar": 3.5, "stack": 4.0, "saltphos": 4.0, "generic": 4.5}
KNN_OUT = 12


def classify_mol(resname, polymer_type=None):
    rn = resname.upper()
    if polymer_type is not None:
        return polymer_type
    if rn in _NA_RESIDUES:
        return "na"
    return "prot"


def residue_vertex_groups(atoms: Sequence[Atom]):
    """Chemical-group vertices: nucleic -> base/sugar/phosphate; protein ->
    sidechain/backbone. Returns (vertex -> atom list, vertex -> label)."""
    groups: Dict[Tuple, List[int]] = defaultdict(list)
    for a in atoms:
        rn = a.resname.upper()
        nm = a.name.upper().replace("*", "'")
        if a.mol == "na":
            if nm in _PHOS_ATOMS:
                g = "phosphate"
            elif nm.startswith("C") or nm in _SUGAR_HINT:
                g = "sugar"
            else:
                g = "base"
        elif a.mol == "prot":
            g = "backbone" if nm in _BACKBONE_ATOMS else "sidechain"
        else:
            continue
        groups[(a.chain, a.resid, rn, g)].append(a.index)
    label_of = {}
    by_index = {a.index: a for a in atoms}
    for vid, key in enumerate(sorted(groups)):
        label_of[vid] = key
        for ai in groups[key]:
            by_index[ai].vertex = vid
    return {vid: groups[key] for vid, key in enumerate(sorted(groups))}, label_of


def build_digraph(atoms: Sequence[Atom], knn=KNN_OUT, scope_mask=None):
    """Vertices/edges from admissible chemistry-channel contacts.

    Channels (first match wins per pair):
      polar   : N/O both sides, <=3.5 A
      stack   : base/aromatic-group atoms both sides, <=4.0 A
      saltphos: phosphate-group or charged-residue atom involved, <=4.0 A
      generic : any heavy-atom pair, <=4.5 A
    Out-degree capped by k-nearest (knn); truncation count recorded.
    Returns (vertices, label_of, edges, trunc_stats); edges[(u,v)] = list of
    (atom_i, atom_j, channel).
    """
    if scope_mask is not None:
        atoms = [a for a in atoms if scope_mask(a)]
    groups, label_of = residue_vertex_groups(atoms)
    idx = [a.index for a in atoms]
    pos = {a.index: a.xyz for a in atoms}
    atom_of = {a.index: a for a in atoms}
    X = np.array([pos[i] for i in idx])
    order = {ai: k for k, ai in enumerate(idx)}
    tree = cKDTree(X)

    def grp(a):
        return label_of.get(a.vertex, (0, 0, "", ""))[3]

    def is_stack(a):
        return (a.mol == "na" and grp(a) == "base") or (
            a.mol == "prot" and a.resname.upper() in _AROMATIC_RES
        )

    def is_saltphos(a):
        if a.mol == "na" and grp(a) == "phosphate":
            return True
        return a.mol == "prot" and a.resname.upper() in _CHARGED_RES

    pairs = tree.query_pairs(CUTOFFS["generic"], output_type="ndarray")
    edges: Dict[Tuple[int, int], list] = defaultdict(list)
    trunc = {"pairs_seen": int(len(pairs))}
    for p, q in pairs:
        a, b = atom_of[idx[p]], atom_of[idx[q]]
        if a.vertex == b.vertex or a.vertex < 0 or b.vertex < 0:
            continue
        if (a.chain, a.resid) == (b.chain, b.resid):
            continue
        d = float(np.linalg.norm(a.xyz - b.xyz))
        chan = None
        if a.element.upper() in ("N", "O") and b.element.upper() in ("N", "O") and d <= 3.5:
            chan = "polar"
        elif is_stack(a) and is_stack(b) and d <= 4.0:
            chan = "stack"
        elif (is_saltphos(a) or is_saltphos(b)) and d <= 4.0:
            chan = "saltphos"
        elif d <= 4.5:
            chan = "generic"
        if chan is None:
            continue
        edges[(a.vertex, b.vertex)].append((a.index, b.index, chan))

    nbr_dist: Dict[int, Dict[int, float]] = defaultdict(dict)
    for (u, v), cl in edges.items():
        d = min(float(np.linalg.norm(pos[i] - pos[j])) for i, j, _ in cl)
        if d < nbr_dist[u].get(v, 1e9):
            nbr_dist[u][v] = d
        if d < nbr_dist[v].get(u, 1e9):
            nbr_dist[v][u] = d
    keep = set()
    truncated = 0
    for u, nbrs in nbr_dist.items():
        ranked = sorted(nbrs, key=lambda v: nbrs[v])
        for v in ranked[:knn]:
            keep.add((u, v))
        truncated += max(0, len(ranked) - knn)
    edges = {k: v for k, v in edges.items() if k in keep}
    trunc["edges_truncated"] = truncated
    # cap union-valued alternatives per patch at MAX_ALT lowest-support pairs
    MAX_ALT = 12
    alt_trunc = 0
    for e, cl in edges.items():
        if len(cl) > MAX_ALT:
            scored = sorted(cl, key=lambda c: np.linalg.norm(pos[c[0]] - pos[c[1]]))
            edges[e] = scored[:MAX_ALT]
            alt_trunc += len(cl) - MAX_ALT
    trunc["alternatives_truncated"] = alt_trunc
    return groups, label_of, edges, trunc


def edge_birth(contacts, pos, elem):
    """Patch birth = min over alternative atom pairs of the two-ball support."""
    best = float("inf")
    for i, j, _ in contacts:
        t = contact_support(
            pos[i], VDW_RADII.get(elem[i], 1.70), pos[j], VDW_RADII.get(elem[j], 1.70)
        )
        if t < best:
            best = t
    return best


def joint_support_2path(c1, c2, pos, elem, cache=None, max_sel=4096):
    """tau* of two patches: min over one alternative per patch of the weighted
    smallest-enclosing-ball support of the selected atom balls.

    Vectorized strict atom-separation lower bound over the full product, then
    branch-and-bound in ascending LB order.
    Returns (tau, point, stats).
    """
    cache = cache if cache is not None else {}
    n1, n2 = len(c1), len(c2)
    k1 = ("__edge__", id(c1))
    k2 = ("__edge__", id(c2))
    if k1 in cache:
        i1, C1, R1, s1 = cache[k1]
    else:
        i1 = np.array([[a, b] for a, b, _ in c1])
        C1 = np.array([pos[i] for i in i1.reshape(-1)]).reshape(n1, 2, 3)
        R1 = np.array([VDW_RADII.get(elem[i], 1.70) for i in i1.reshape(-1)]).reshape(n1, 2)
        d1 = np.linalg.norm(C1[:, 0] - C1[:, 1], axis=1)
        s1 = np.maximum(0.0, 0.5 * (d1 - R1.sum(1)))
        cache[k1] = (i1, C1, R1, s1)
    if k2 in cache:
        i2, C2, R2, s2 = cache[k2]
    else:
        i2 = np.array([[a, b] for a, b, _ in c2])
        C2 = np.array([pos[i] for i in i2.reshape(-1)]).reshape(n2, 2, 3)
        R2 = np.array([VDW_RADII.get(elem[i], 1.70) for i in i2.reshape(-1)]).reshape(n2, 2)
        d2 = np.linalg.norm(C2[:, 0] - C2[:, 1], axis=1)
        s2 = np.maximum(0.0, 0.5 * (d2 - R2.sum(1)))
        cache[k2] = (i2, C2, R2, s2)
    # strict atom-separation LB between each pair of contacts (n1,n2,2,2)
    dist = np.linalg.norm(C1[:, None, :, None, :] - C2[None, :, None, :, :], axis=4)
    sep = np.maximum(0.0, 0.5 * (dist - R1[:, None, :, None] - R2[None, :, None, :])).max(
        axis=(2, 3)
    )
    lb = np.maximum(np.maximum(s1[:, None], s2[None, :]), sep)
    flat = np.argsort(lb, axis=None)
    # Fast path: tau* >= lb_min always; if a cheap candidate point satisfies
    # all balls at tau = lb(sel), the joint support is exactly lb(sel).
    # Test the top selections' atom sets against contact midpoints / centres.
    pts_cand = np.vstack([C1.mean(1), C2.mean(1)])
    f0 = flat[0]
    l = lb.flat[f0]
    a_i, b_i = divmod(int(f0), n2)
    ids = np.unique(np.r_[i1[a_i], i2[b_i]])
    C = np.array([pos[i] for i in ids])
    R = np.array([VDW_RADII.get(elem[i], 1.70) for i in ids])
    cands = np.vstack([pts_cand, C.mean(0, keepdims=True), C])
    viol = (np.linalg.norm(cands[:, None, :] - C[None, :, :], axis=2) - R[None, :]).max(1)
    k = int(viol.argmin())
    if viol[k] <= l + 1e-9:
        return (
            float(l),
            cands[k],
            {
                "explored": 0,
                "pruned": len(flat),
                "truncated": 0,
                "n_sel": int(len(flat)),
                "fast": 1,
            },
        )
    best = float("inf")
    best_pt = np.zeros(3)
    explored = 0
    pruned = 0
    truncated = 0
    for f in flat:
        l = lb.flat[f]
        if l >= best - 1e-10:
            pruned += len(flat) - explored - pruned
            break
        if explored >= max_sel:
            truncated = 1
            break
        a_idx, b_idx = divmod(int(f), n2)
        a = i1[a_idx]
        b = i2[b_idx]
        ids = tuple(sorted({int(a[0]), int(a[1]), int(b[0]), int(b[1])}))
        if ids not in cache:
            C = np.array([pos[i] for i in ids])
            R = np.array([VDW_RADII.get(elem[i], 1.70) for i in ids])
            cache[ids] = support_balls(C, R)
        tau, pt, ok = cache[ids]
        explored += 1
        if ok and tau < best - 1e-10:
            best, best_pt = tau, pt
    return (
        best,
        best_pt,
        {"explored": explored, "pruned": pruned, "truncated": truncated, "n_sel": int(len(flat))},
    )


# ---------------------------------------------------------------------------
# Omega_2 enumeration.
# ---------------------------------------------------------------------------


def enumerate_omega2(edge_keys: Iterable[Tuple[int, int]]):
    """Final-graph spanning set. Add early_fillings separately for each filtration.

    'tri':  (i,j,k), bd {ij, jk, ik}
    'sq':   (i,j,l,k) = ijl - ikl, bd {ij, jl, ik, kl}, 2paths [(i,j,l),(i,k,l)]
    'dbl':  (i,j,i), bd {ij, ji}
    """
    E = set(edge_keys)
    adj = {u: [v for x, v in E if x == u] for u in {u for u, _ in E}}
    paths2 = [(i, j, k) for i in adj for j in adj[i] for k in adj.get(j, []) if k != i]
    dbl = sorted({(i, j) for i in adj for j in adj[i] if i in adj.get(j, []) and i < j})
    elems = []
    conv = defaultdict(list)
    for i, j, k in paths2:
        if (i, k) in E:
            elems.append(
                {"kind": "tri", "path": (i, j, k), "bd": frozenset(((i, j), (j, k), (i, k)))}
            )
        else:
            conv[(i, k)].append(j)
    for (i, l), mids in conv.items():
        for a, b in combinations(sorted(mids), 2):
            elems.append(
                {
                    "kind": "sq",
                    "path": (i, a, l, b),
                    "bd": frozenset(((i, a), (a, l), (i, b), (b, l))),
                    "paths": [(i, a, l), (i, b, l)],
                }
            )
    for i, j in dbl:
        elems.append({"kind": "dbl", "path": (i, j, i), "bd": frozenset(((i, j), (j, i)))})
    return elems


def early_fillings(edge_births, path_births):
    """Extra filtered boundary columns before a shortcut appears, over F2.

    With the shortcut forbidden, the coefficients of parallel paths must
    sum to zero. Differences to the earliest active path span this kernel
    at every scale. At shortcut birth the triangle columns suffice. Groups
    without a final shortcut already have all differences in enumerate_omega2.
    """
    groups = defaultdict(list)
    for (i, j, k), birth in path_births.items():
        if i != k and (i, k) in edge_births and birth < edge_births[i, k]:
            groups[i, k].append((birth, j))
    extra = []
    for (i, k), paths in groups.items():
        paths.sort()
        anchor = paths[0][1]
        for birth, j in paths[1:]:
            bd = frozenset(((i, anchor), (anchor, k), (i, j), (j, k)))
            extra.append((birth, bd))
    return extra


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def persistence_h1(
    edge_births: Mapping[Tuple[int, int], float],
    elem_births: Sequence[float],
    elem_bds: Sequence[frozenset],
    n_vertices: int = 0,
):
    """Joint sparse F2 boundary reduction over vertices + edges + Omega_2
    elements, ordered by (birth, dimension).  An edge that reduces away on
    vertex pivots is an H0 pairing (spanning-tree edge); only cycle-creating
    edges are H1 births.  A 2-element's reduced column kills the H1 class
    created by its pivot edge.

    Returns (killed_intervals, infinite_births): killed = (edge_birth,
    elem_birth) pairs; infinite = births of unpaired H1 creators.
    """
    verts = sorted(
        {v for e in edge_births for v in e} | (set(range(n_vertices)) if n_vertices else set())
    )
    nv = len(verts)
    edge_list = sorted(edge_births)
    eidx = {e: k for k, e in enumerate(edge_list)}
    # simplex table: (birth, dim, boundary-as-set-of-simplex-indices)
    births = [0.0] * nv + [edge_births[e] for e in edge_list] + list(elem_births)
    dims = [0] * nv + [1] * len(edge_list) + [2] * len(elem_births)
    bounds = [frozenset()] * nv
    vidx = {v: k for k, v in enumerate(verts)}
    for k, (i, j) in enumerate(edge_list):
        bounds.append(frozenset((vidx[i], vidx[j])))
    for bd in elem_bds:
        bounds.append(frozenset(nv + eidx[e] for e in bd if e in eidx))
    order = sorted(range(len(births)), key=lambda s: (births[s], dims[s], s))
    rank = {s: r for r, s in enumerate(order)}
    low = {}  # pivot rank -> reduced column (set of ranks)
    paired_death = {}  # creator simplex -> death birth
    creators = set()
    for c in order:
        col = {rank[b] for b in bounds[c]}
        while col:
            pivot = max(col)
            if pivot in low:
                col ^= low[pivot]
            else:
                low[pivot] = col
                paired_death[order[pivot]] = births[c]
                break
        if not col:
            creators.add(c)
    intervals = [(births[p], paired_death[p]) for p in paired_death if dims[p] == 1]
    infinite = [births[c] for c in creators if dims[c] == 1 and c not in paired_death]
    return intervals, infinite


def persistence_h0(n_vertices: int, edge_births: Mapping[Tuple[int, int], float]):
    uf = UnionFind(n_vertices)
    intervals = []
    for (u, v), t in sorted(edge_births.items(), key=lambda kv: kv[1]):
        if uf.find(u) != uf.find(v):
            uf.union(u, v)
            intervals.append((0.0, t))
    roots = {uf.find(v) for v in range(n_vertices)}
    intervals += [(0.0, float("inf"))] * max(1, len(roots))
    return intervals


# ---------------------------------------------------------------------------
# Feature blocks.
# ---------------------------------------------------------------------------

GRID = np.linspace(0.0, 3.0, 13)  # 12 levels


def _betti(intervals, grid):
    out = np.zeros(len(grid))
    for b, d in intervals:
        out += ((grid >= b) & (grid < d)).astype(float)
    return out


def compute_features(vertices, label_of, edges, pos, elem, atoms_for_burial):
    """PW/CW filtrations on the same Omega_2 complex -> (features, per_vert_gaps, info)."""
    eb = {e: edge_birth(c, pos, elem) for e, c in edges.items()}
    om2 = enumerate_omega2(edges.keys())
    support_cache = {}
    gap_rows = []  # (delta, tau, pair_max, chan_pair, vclass_pair, 2path)
    per_vert_gaps = defaultdict(list)
    stat = {"sel_explored": 0, "sel_truncated": 0}
    two_tau = {}  # 2path -> (tau, point)

    def path_tau(i, j, k):
        key = (i, j, k)
        if key in two_tau:
            return two_tau[key]
        e1 = edges.get((i, j))
        e2 = edges.get((j, k))
        if not e1 or not e2:
            two_tau[key] = (float("inf"), np.zeros(3))
            return two_tau[key]
        tau, pt, st = joint_support_2path(e1, e2, pos, elem, cache=support_cache)
        stat["sel_explored"] += st["explored"]
        stat["sel_truncated"] += st["truncated"]
        two_tau[key] = (tau, pt)
        pair_max = max(eb[(i, j)], eb[(j, k)])
        c1 = {c[2] for c in e1}
        c2 = {c[2] for c in e2}
        chan = "+".join(sorted(c1)) + ">" + "+".join(sorted(c2))
        vc = label_of.get(i, (0, 0, "?", "?"))[3] + ">" + label_of.get(k, (0, 0, "?", "?"))[3]
        delta = max(0.0, tau - pair_max) if np.isfinite(tau) else float("nan")
        gap_rows.append((delta, tau, pair_max, chan, vc, (i, j, k)))
        if np.isfinite(delta):
            for v in (i, j, k):
                per_vert_gaps[v].append(delta)
        return two_tau[key]

    pw_b, cw_b, o2_bds = [], [], []
    for el in om2:
        if el["kind"] == "tri":
            i, j, k = el["path"]
            t2, _ = path_tau(i, j, k)
            pw = max(eb[(i, j)], eb[(j, k)], eb[(i, k)])
            cw = max(t2, eb[(i, k)])
        elif el["kind"] == "sq":
            i, a, l, b = el["path"]
            t1, _ = path_tau(i, a, l)
            t2, _ = path_tau(i, b, l)
            pw = max(eb[(i, a)], eb[(a, l)], eb[(i, b)], eb[(b, l)])
            cw = max(t1, t2)
        else:
            i, j = el["path"][:2]
            t, _ = path_tau(i, j, i)
            pw = max(eb[(i, j)], eb[(j, i)])
            cw = t
        pw_b.append(pw)
        cw_b.append(max(pw, cw))  # roundoff at simultaneous edge and path events
        o2_bds.append(el["bd"])

    feats = {}
    h1 = {}
    # Keep motif statistics separate from additional homology columns.
    extra_columns = {}
    for tag, births in (("pw", pw_b), ("cw", cw_b)):
        times = {}
        for (i, j, k), (tau, _) in two_tau.items():
            t = max(eb[i, j], eb[j, k])
            times[i, j, k] = t if tag == "pw" else max(t, tau)
        extra = early_fillings(eb, times)
        extra_columns[tag] = extra
        h1i, h1inf = persistence_h1(
            eb, births + [t for t, _ in extra], o2_bds + [bd for _, bd in extra], len(vertices)
        )
        h1[tag] = (h1i, h1inf)
        h0 = persistence_h0(len(vertices), eb)
        fin = [(b, d) for b, d in h1i if np.isfinite(d)]
        feats[f"c2_{tag}_h0_n"] = len(h0)
        feats[f"c2_{tag}_h1_n"] = len(fin) + len(h1inf)
        feats[f"c2_{tag}_h1_inf"] = len(h1inf)
        feats[f"c2_{tag}_h1_totpers"] = float(sum(d - b for b, d in fin))
        feats[f"c2_{tag}_h1_maxpers"] = float(max((d - b for b, d in fin), default=0.0))
        for g, v in zip(GRID, _betti(fin, GRID)):
            feats[f"c2_{tag}_b1_{g:.2f}"] = float(v)

    # Block 2: CW - PW difference
    dif = _betti([(b, d) for b, d in h1["cw"][0] if np.isfinite(d)], GRID) - _betti(
        [(b, d) for b, d in h1["pw"][0] if np.isfinite(d)], GRID
    )
    for g, v in zip(GRID, dif):
        feats[f"c2_dif_b1_{g:.2f}"] = float(v)
    feats["c2_dif_totpers"] = feats["c2_cw_h1_totpers"] - feats["c2_pw_h1_totpers"]
    feats["c2_dif_b1_l1"] = float(np.abs(dif).sum())
    delays = [c - p for p, c in zip(pw_b, cw_b) if np.isfinite(p) and np.isfinite(c)]
    feats["c2_dif_delayed_n"] = int(sum(1 for x in delays if x > 1e-9))
    feats["c2_dif_delay_mean"] = float(np.mean(delays)) if delays else 0.0
    feats["c2_dif_delay_max"] = float(np.max(delays)) if delays else 0.0
    if delays:
        feats["c2_dif_delay_p50"] = float(np.quantile(delays, 0.5))
        feats["c2_dif_delay_p90"] = float(np.quantile(delays, 0.9))

    # Block 3: jointness-gap distribution over all 2-paths
    deltas = np.array([r[0] for r in gap_rows if np.isfinite(r[0])])
    feats["c2_gap_n"] = int(len(deltas))
    if len(deltas):
        for q in (10, 25, 50, 75, 90):
            feats[f"c2_gap_q{q}"] = float(np.quantile(deltas, q / 100))
        for thr in (0.1, 0.3, 0.5):
            feats[f"c2_gap_gt{str(thr).replace('.', 'p')}"] = float((deltas > thr).mean())
        feats["c2_gap_mean"] = float(deltas.mean())
        feats["c2_gap_max"] = float(deltas.max())

    def agg_by(idx, prefix):
        groups = defaultdict(list)
        for r in gap_rows:
            if np.isfinite(r[0]):
                groups[r[idx]].append(r[0])
        for name, vals in sorted(groups.items()):
            v = np.asarray(vals)
            feats[f"c2_gap_{prefix}_{name}_n"] = len(v)
            feats[f"c2_gap_{prefix}_{name}_mean"] = float(v.mean())
            feats[f"c2_gap_{prefix}_{name}_max"] = float(v.max())
            feats[f"c2_gap_{prefix}_{name}_gt0p3"] = float((v > 0.3).mean())

    agg_by(3, "chan")
    agg_by(4, "vcls")

    # Block 4: witness point-cloud statistics
    wpts = [pt for tau, pt in two_tau.values() if np.isfinite(tau)]
    wts = [tau for tau, pt in two_tau.values() if np.isfinite(tau)]
    feats["c2_wit_n"] = len(wpts)
    if wpts:
        wt = np.asarray(wts)
        W = np.asarray(wpts)
        feats["c2_wit_le0p3"] = int((wt <= 0.3).sum())
        feats["c2_wit_le0p5"] = int((wt <= 0.5).sum())
        feats["c2_wit_density"] = float(len(wpts) / max(1e-9, np.ptp(W, axis=0).prod()))
        all_xyz = np.asarray([a.xyz for a in atoms_for_burial])
        if len(all_xyz):
            tree = cKDTree(all_xyz)
            bur = np.array([len(tree.query_ball_point(p, 8.0)) for p in W])
            feats["c2_wit_burial_mean"] = float(bur.mean())
            feats["c2_wit_burial_max"] = float(bur.max())
        if len(W) > 1:
            nn = cKDTree(W).query(W, k=2)[0][:, 1]
            feats["c2_wit_density_nn"] = float(nn.mean())

    # Block 5: per-vertex gap distributions (model-level summaries)
    if per_vert_gaps:
        vm = np.array([np.mean(v) for v in per_vert_gaps.values()])
        vx = np.array([np.max(v) for v in per_vert_gaps.values()])
        feats["c2_vgap_mean_mean"] = float(vm.mean())
        feats["c2_vgap_mean_max"] = float(vm.max())
        feats["c2_vgap_max_mean"] = float(vx.mean())
        feats["c2_vgap_n_vertices"] = len(per_vert_gaps)
    feats["c2_n_vertices"] = len(vertices)
    feats["c2_n_edges"] = len(edges)
    feats["c2_n_o2"] = len(om2)
    feats["c2_sel_truncated"] = stat["sel_truncated"]
    h1_full = {}
    for tag, (iv, inf) in h1.items():
        h1_full[tag] = list(iv) + [(b, float("inf")) for b in inf]
    return (
        feats,
        per_vert_gaps,
        {
            "two_tau": two_tau,
            "stat": stat,
            "h1": h1_full,
            "h1_elements": o2_bds,
            "early_fillings": extra_columns,
        },
    )


# ---------------------------------------------------------------------------
# Two-diamond validation construction (verify_geometric_filtration.py).
# ---------------------------------------------------------------------------


class _GF2Span:
    def __init__(self):
        self.cols = []

    def insert(self, col):
        col = set(col)
        while col:
            mx = max(col)
            hit = next((c for c in self.cols if mx in c), None)
            if hit is None:
                self.cols.append(col)
                return
            col ^= hit

    @property
    def rank(self):
        return len(self.cols)


def _path_boundary(p):
    a, b, d = p
    return {(b, d): 1, (a, d): 1, (a, b): 1}


def two_diamonds(exchange):
    """Faithful port of two_diamonds() from verify_geometric_filtration.py."""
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

    def dimensions(t, joint):
        full = _GF2Span()
        forbidden = _GF2Span()
        for p in paths:
            if not joint or delays[p] <= t:
                chain = _path_boundary(p)
                full.insert(chain.keys())
                forbidden.insert({e for e in chain if e not in edges})
        return 2 - full.rank + forbidden.rank

    pairwise = [dimensions(t, False) for t in [0, 0.375, 0.75]]
    common = [dimensions(t, True) for t in [0, 0.375, 0.75]]
    return {"pairwise_h1": pairwise, "common_h1": common, "paths": paths}
