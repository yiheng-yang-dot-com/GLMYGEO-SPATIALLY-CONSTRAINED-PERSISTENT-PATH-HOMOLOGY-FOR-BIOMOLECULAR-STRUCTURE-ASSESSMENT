#!/usr/bin/env python3
"""Build protein-only zinc candidates and descriptors for the study splits.

Use zinc_report.py to fit the two classifiers and choose operating points.
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from paths import DATA, WORK  # noqa: E402
from study_splits import verify_study_splits  # noqa: E402

WORK_ZN = WORK / "zinc"
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pickle
import math
import time
from collections import Counter, defaultdict
from itertools import combinations, product
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import auc

AA_SET = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "ASH",
    "CYS",
    "CYX",
    "CYN",
    "GLN",
    "GLU",
    "GLH",
    "GLY",
    "HIS",
    "HID",
    "HIE",
    "HIP",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "MSE",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}
CHED_MAP = {
    "CYS": "C",
    "CYX": "C",
    "CYN": "C",
    "HIS": "H",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "ASP": "D",
    "ASH": "D",
    "GLU": "E",
    "GLH": "E",
}
AUX_DONORS = {
    ("ASN", "OD1"): 2.08,
    ("GLN", "OE1"): 2.08,
    ("SER", "OG"): 2.08,
    ("THR", "OG1"): 2.08,
    ("TYR", "OH"): 2.06,
    ("MET", "SD"): 2.34,
    ("MSE", "SE"): 2.42,
}

# 26 directions on unit sphere for 3D pocket enclosure
_DIRS = []
for dx in (-1, 0, 1):
    for dy in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if dx == 0 and dy == 0 and dz == 0:
                continue
            v = np.array([dx, dy, dz], dtype=float)
            _DIRS.append(v / np.linalg.norm(v))
SPHERE_DIRS = np.asarray(_DIRS, dtype=float)  # (26, 3)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


def read_protein_assembly(path):
    """Parse all symmetry models of a PDB or mmCIF into one unified assembly,
    stripping all metals, waters, and exogenous ligands."""
    pstr = str(path)
    if pstr.endswith(".pdb"):
        st = gemmi.read_pdb(pstr)
    else:
        st = gemmi.read_structure(pstr)

    atoms = []  # list of dicts
    residues = []  # list of dicts with atom map
    for m_idx, model in enumerate(st):
        for chain in model:
            cname = chain.name.strip() or "A"
            for res_ord, res in enumerate(chain):
                rname = res.name.strip().upper()
                if rname not in AA_SET:
                    continue
                chosen = {}
                for atom in res:
                    if atom.element.is_hydrogen:
                        continue
                    aname = atom.name.strip().upper()
                    old = chosen.get(aname)
                    if old is None or (atom.occ, atom.altloc) > (old.occ, old.altloc):
                        chosen[aname] = atom
                if not chosen:
                    continue
                ruid = (m_idx, cname, int(res.seqid.num), str(res.seqid.icode).strip())
                rmap = {}
                for aname, atom in chosen.items():
                    xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                    idx = len(atoms)
                    el = atom.element.name.upper()
                    atoms.append(
                        {
                            "idx": idx,
                            "xyz": xyz,
                            "elem": el,
                            "aname": aname,
                            "rname": rname,
                            "ruid": ruid,
                            "chain_uid": (m_idx, cname),
                            "resseq": int(res.seqid.num),
                            "res_ord": res_ord,
                            "bfac": float(atom.b_iso),
                            "occ": float(atom.occ),
                        }
                    )
                    rmap[aname] = idx
                residues.append(
                    {
                        "rname": rname,
                        "ruid": ruid,
                        "chain_uid": (m_idx, cname),
                        "resseq": int(res.seqid.num),
                        "res_ord": res_ord,
                        "amap": rmap,
                    }
                )
    return atoms, residues


def extract_zn_truth_cif(path, min_res=None):
    """Extract reference Zn coordinates from cif.gz / pdb structure (for train/val/holdout)."""
    pstr = str(path)
    st = gemmi.read_pdb(pstr) if pstr.endswith(".pdb") else gemmi.read_structure(pstr)
    zns = []
    prot_pts = []
    prot_ruids = []
    for m_idx, model in enumerate(st):
        for chain in model:
            for res in chain:
                rname = res.name.strip().upper()
                if rname == "ZN":
                    chosen = {}
                    for a in res:
                        if a.element.name.upper() == "ZN" and (
                            a.name not in chosen or a.occ > chosen[a.name].occ
                        ):
                            chosen[a.name] = a
                    for a in chosen.values():
                        if a.occ > 0.5 or min_res is None:
                            zns.append(([a.pos.x, a.pos.y, a.pos.z], float(a.occ)))
                elif rname in AA_SET:
                    ruid = (m_idx, chain.name, int(res.seqid.num), str(res.seqid.icode))
                    for a in res:
                        if not a.element.is_hydrogen:
                            prot_pts.append([a.pos.x, a.pos.y, a.pos.z])
                            prot_ruids.append(ruid)
    if not zns:
        return np.zeros((0, 3), dtype=float)
    if min_res is None:
        return np.asarray([z[0] for z in zns], dtype=float).reshape(-1, 3)
    if not prot_pts:
        return np.zeros((0, 3), dtype=float)
    tree = cKDTree(np.asarray(prot_pts, dtype=float))
    kept = []
    for xyz, occ in zns:
        if occ <= 0.5:
            continue
        idx = tree.query_ball_point(xyz, 2.8)
        if len({prot_ruids[i] for i in idx}) >= min_res:
            kept.append(xyz)
    return np.asarray(kept, dtype=float).reshape(-1, 3) if kept else np.zeros((0, 3), dtype=float)


def build_patches_and_aux(atoms, residues):
    """Construct union-valued stereochemical patches P_u for CHED residues
    and auxiliary donor table."""
    patches = []
    aux_list = []

    for r in residues:
        rn = r["rname"]
        am = r["amap"]
        aa = CHED_MAP.get(rn)

        # Auxiliary mainchain O (and N-terminus N)
        if "O" in am:
            oi = am["O"]
            aux_list.append((atoms[oi]["xyz"], 2.08, oi, r["ruid"], "MC_O"))
        if r["res_ord"] == 0 and "N" in am:
            ni = am["N"]
            aux_list.append((atoms[ni]["xyz"], 2.12, ni, r["ruid"], "NTERM"))

        if aa is None:
            for (arn, aan), r0 in AUX_DONORS.items():
                if rn == arn and aan in am:
                    ai = am[aan]
                    aux_list.append((atoms[ai]["xyz"], r0, ai, r["ruid"], arn))
            continue

        elems = []
        exclude_Clash_idxs = set()

        if aa == "C" and "SG" in am:
            sgi = am["SG"]
            sg = atoms[sgi]["xyz"]
            exclude_Clash_idxs.add(sgi)
            if "CB" in am:
                cbi = am["CB"]
                exclude_Clash_idxs.add(cbi)
                ray = _unit(sg - atoms[cbi]["xyz"])
                cb_vec = _unit(atoms[cbi]["xyz"] - sg)
            else:
                ray = np.array([1.0, 0.0, 0.0])
                cb_vec = np.array([-1.0, 0.0, 0.0])
            elems.append(
                {
                    "kind": "CYS",
                    "xyz": sg,
                    "r0": 2.32,
                    "flip": 0,
                    "bident": 0,
                    "ray": ray,
                    "cb_vec": cb_vec,
                    "atom_idxs": (sgi,),
                    "bfac": atoms[sgi]["bfac"],
                    "occ": atoms[sgi]["occ"],
                }
            )

        elif aa == "H":
            ring_names = ("CG", "ND1", "CE1", "NE2", "CD2")
            for k in ring_names:
                if k in am:
                    exclude_Clash_idxs.add(am[k])
            specs = [
                ("NE2", "CE1", "CD2", 0, 2.10),
                ("ND1", "CE1", "CG", 0, 2.10),
                ("CE1", "NE2", "ND1", 1, 2.13),
                ("CD2", "NE2", "CG", 1, 2.13),
            ]
            for B_n, A_n, C_n, flip, r0 in specs:
                if B_n in am and A_n in am and C_n in am:
                    bi, ai, ci = am[B_n], am[A_n], am[C_n]
                    B = atoms[bi]["xyz"]
                    A = atoms[ai]["xyz"]
                    C = atoms[ci]["xyz"]
                    D = 0.5 * (A + C)
                    ray = _unit(B - D)
                    base_u = _unit(A - C)
                    norm_u = _unit(np.cross(B - A, C - A))
                    elems.append(
                        {
                            "kind": "HIS",
                            "xyz": B,
                            "D": D,
                            "r0": r0,
                            "flip": flip,
                            "bident": 0,
                            "ray": ray,
                            "base_u": base_u,
                            "norm_u": norm_u,
                            "atom_idxs": (bi,),
                            "bfac": atoms[bi]["bfac"],
                            "occ": atoms[bi]["occ"],
                        }
                    )

        elif aa in ("D", "E"):
            c_n, o1_n, o2_n = ("CG", "OD1", "OD2") if aa == "D" else ("CD", "OE1", "OE2")
            for k in (c_n, o1_n, o2_n):
                if k in am:
                    exclude_Clash_idxs.add(am[k])
            if o1_n in am and o2_n in am:
                o1i, o2i = am[o1_n], am[o2_n]
                O1, O2 = atoms[o1i]["xyz"], atoms[o2i]["xyz"]
                Cp = atoms[am[c_n]]["xyz"] if c_n in am else (0.5 * (O1 + O2))
                norm_u = _unit(np.cross(O1 - Cp, O2 - Cp))
                for oi, Oxyz in ((o1i, O1), (o2i, O2)):
                    elems.append(
                        {
                            "kind": "COO",
                            "xyz": Oxyz,
                            "Cp": Cp,
                            "r0": 2.05,
                            "flip": 0,
                            "bident": 0,
                            "ray": _unit(Oxyz - Cp),
                            "norm_u": norm_u,
                            "atom_idxs": (oi,),
                            "bfac": atoms[oi]["bfac"],
                            "occ": atoms[oi]["occ"],
                        }
                    )
                M = 0.5 * (O1 + O2)
                elems.append(
                    {
                        "kind": "COO",
                        "xyz": M,
                        "Cp": Cp,
                        "r0": 1.92,
                        "flip": 0,
                        "bident": 1,
                        "ray": _unit(M - Cp),
                        "norm_u": norm_u,
                        "atom_idxs": (o1i, o2i),
                        "bfac": 0.5 * (atoms[o1i]["bfac"] + atoms[o2i]["bfac"]),
                        "occ": min(atoms[o1i]["occ"], atoms[o2i]["occ"]),
                    }
                )
            else:
                for on in (o1_n, o2_n):
                    if on in am:
                        oi = am[on]
                        Oxyz = atoms[oi]["xyz"]
                        elems.append(
                            {
                                "kind": "COO",
                                "xyz": Oxyz,
                                "Cp": Oxyz,
                                "r0": 2.05,
                                "flip": 0,
                                "bident": 0,
                                "ray": np.array([1.0, 0.0, 0.0]),
                                "norm_u": np.array([0.0, 0.0, 1.0]),
                                "atom_idxs": (oi,),
                                "bfac": atoms[oi]["bfac"],
                                "occ": atoms[oi]["occ"],
                            }
                        )

        if elems:
            pts = np.array([e["xyz"] for e in elems])
            patches.append(
                {
                    "pid_idx": len(patches),
                    "aa": aa,
                    "rname": rn,
                    "ruid": r["ruid"],
                    "chain_uid": r["chain_uid"],
                    "resseq": r["resseq"],
                    "elems": elems,
                    "center": pts.mean(axis=0),
                    "excl_idxs": exclude_Clash_idxs,
                }
            )

    return patches, aux_list


def _his_checks(x, e):
    """Return (out_cos, dif_base_deg, dif_plane_deg) for a HIS element at point x."""
    v = x - e["D"]
    n = np.linalg.norm(v)
    if n < 1e-8:
        return -1.0, 90.0, 90.0
    u = v / n
    out_cos = float(np.dot(u, e["ray"]))
    cos_b = float(np.clip(np.dot(u, e["base_u"]), -1.0, 1.0))
    dif_base = abs(math.degrees(math.acos(cos_b)) - 90.0)
    sin_p = float(np.clip(np.dot(u, e["norm_u"]), -1.0, 1.0))
    dif_plane = abs(math.degrees(math.asin(sin_p)))
    return out_cos, dif_base, dif_plane


def _trilaterate_3(a1, r1, a2, r2, a3, r3):
    """Closed-form 3-sphere intersection / planar projection in R^3.
    Returns list of 1 or 2 candidate 3D points."""
    v21 = a2 - a1
    d = np.linalg.norm(v21)
    if d < 1e-6:
        return [a1.copy()]
    ex = v21 / d
    v31 = a3 - a1
    i = float(np.dot(ex, v31))
    perp = v31 - i * ex
    j = np.linalg.norm(perp)
    if j < 1e-6:
        return [0.5 * (a1 + a2)]
    ey = perp / j
    ez = np.cross(ex, ey)
    x = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    y = (r1 * r1 - r3 * r3 + i * i + j * j - 2.0 * i * x) / (2.0 * j)
    z2 = r1 * r1 - x * x - y * y
    base = a1 + x * ex + y * ey
    if z2 > 1e-4:
        z = math.sqrt(z2)
        return [base + z * ez, base - z * ez]
    return [base]


def _polish_shell(x0, elems):
    """6 Gauss-Newton steps minimizing weighted spherical-shell + His-plane residual."""
    x = x0.copy()
    centers = np.array([e["xyz"] for e in elems], dtype=float)
    radii = np.array([e["r0"] for e in elems], dtype=float)
    weights = np.array([0.82 if e["flip"] else 1.0 for e in elems], dtype=float)
    his_planes = [
        (i, e["xyz"], e["norm_u"], e["ray"]) for i, e in enumerate(elems) if e["kind"] == "HIS"
    ]

    for _ in range(6):
        diff = x[None, :] - centers  # (k, 3)
        dist = np.linalg.norm(diff, axis=1)
        valid = dist > 1e-6
        if not valid.all():
            break
        u = diff / dist[:, None]  # (k, 3)
        res = (dist - radii) * weights
        J = u * weights[:, None]
        # Damped Gauss-Newton: (J^T J + 0.05 I) dx = -J^T res
        H = J.T @ J + 0.05 * np.eye(3)
        g = J.T @ res
        for _, B, n_u, ray_u in his_planes:
            # Soft in-plane pull + lone-pair ray pull
            dp = float(np.dot(x - B, n_u))
            H += 0.06 * np.outer(n_u, n_u)
            g += 0.06 * dp * n_u
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        sn = np.linalg.norm(step)
        if sn > 0.5:
            step *= 0.5 / sn
        x = x + step
        if sn < 1e-4:
            break
    return x


def _pairwise_birth(elems):
    """Exact pairwise support birth tau_pw over active donor elements."""
    k = len(elems)
    tau_pw = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            d = float(np.linalg.norm(elems[i]["xyz"] - elems[j]["xyz"]))
            ri, rj = elems[i]["r0"], elems[j]["r0"]
            gap_hi = max(0.0, 0.5 * (d - (ri + rj)))
            gap_lo = max(0.0, 0.5 * (abs(ri - rj) - d))
            tau_pw = max(tau_pw, gap_hi, gap_lo)
    return tau_pw


def _local_witness_statistics(x, atoms, near_idxs):
    """Approximate joint support for triples of up to 18 nearby N/O/S atoms.

    The last two values summarize support on triangles, without homology reduction.
    """
    cand = [i for i in near_idxs if atoms[i]["elem"] in ("N", "O", "S")]
    if len(cand) < 3:
        return (len(cand), 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    cand.sort(key=lambda i: float(np.sum((atoms[i]["xyz"] - x) ** 2)))
    cand = cand[:18]
    P = np.array([atoms[i]["xyz"] for i in cand], dtype=float)
    R = np.array([1.75 if atoms[i]["elem"] == "S" else 1.52 for i in cand], dtype=float)
    m = len(cand)
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    # Edge birth: max(0, (d - (ri+rj))/2) for d <= 4.8 A
    eb = np.maximum(0.0, 0.5 * (D - (R[:, None] + R[None, :])))
    adj = (D > 1e-3) & (D <= 4.8)
    n_edges = int(np.triu(adj, 1).sum())
    if n_edges < 2:
        return (m, n_edges, 0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Enumerate 2-paths / triangles i < j < k or wedges (i - j - k)
    gaps = []
    pw_tri = []
    cw_tri = []
    for j in range(m):
        nbrs = np.where(adj[j])[0]
        for a_i in range(len(nbrs)):
            u = nbrs[a_i]
            for b_i in range(a_i + 1, len(nbrs)):
                w = nbrs[b_i]
                b_pw = max(eb[u, j], eb[j, w])
                # Approximate a three-ball witness with four farthest-point updates
                pts3 = P[[u, j, w]]
                rs3 = R[[u, j, w]]
                c0 = pts3.mean(axis=0)
                for _ in range(4):
                    dv = np.linalg.norm(pts3 - c0[None, :], axis=1) - rs3
                    k_max = int(np.argmax(dv))
                    vec = pts3[k_max] - c0
                    vn = np.linalg.norm(vec)
                    if vn > 1e-6:
                        c0 = c0 + 0.35 * vec
                b_cw = float(
                    max(
                        b_pw,
                        np.max(np.maximum(0.0, np.linalg.norm(pts3 - c0[None, :], axis=1) - rs3)),
                    )
                )
                gaps.append(b_cw - b_pw)
                if adj[u, w]:
                    pw_tri.append(max(b_pw, eb[u, w]))
                    cw_tri.append(b_cw)

    gaps_arr = np.asarray(gaps, dtype=float) if gaps else np.zeros(1)
    n_tri = len(pw_tri) // 3
    pw_sum = float(np.sum(pw_tri)) / 3.0 if pw_tri else 0.0
    cw_sum = float(np.sum(cw_tri)) / 3.0 if cw_tri else 0.0
    return (
        m,
        n_edges,
        n_tri,
        float(np.median(gaps_arr)),
        float(np.quantile(gaps_arr, 0.90)),
        float(np.max(gaps_arr)),
        cw_sum - pw_sum,
        cw_sum,
    )


def generate_structure_candidates(path):
    """Construct common-witness candidates and descriptors on one structure."""
    atoms, residues = read_protein_assembly(path)
    if not atoms:
        return np.zeros((0, 3)), [], []

    all_xyz = np.array([a["xyz"] for a in atoms], dtype=float)
    atree = cKDTree(all_xyz)
    med_bfac = float(np.median([a["bfac"] for a in atoms if a["bfac"] > 0] or [25.0]))

    patches, aux_list = build_patches_and_aux(atoms, residues)
    if len(patches) < 2:
        return np.zeros((0, 3)), [], []

    aux_xyz = np.array([a[0] for a in aux_list], dtype=float) if aux_list else np.zeros((0, 3))
    aux_tree = cKDTree(aux_xyz) if len(aux_xyz) else None

    # Build CHED patch compatibility graph
    p_centers = np.array([p["center"] for p in patches], dtype=float)
    ptree = cKDTree(p_centers)
    adj = defaultdict(set)
    edge_pairs = []
    for u, pu in enumerate(patches):
        for v in ptree.query_ball_point(pu["center"], 8.5):
            if v <= u:
                continue
            pv = patches[v]
            # Check min donor-donor distance
            dmin = min(
                float(np.linalg.norm(eu["xyz"] - ev["xyz"]))
                for eu in pu["elems"]
                for ev in pv["elems"]
            )
            if 2.35 <= dmin <= 6.20:
                adj[u].add(v)
                adj[v].add(u)
                edge_pairs.append((u, v))

    raw_witnesses = []  # dicts with x, elems, patch_ids, order_init

    # --- 1. Order k>=3 Common Witnesses (Triangles upgraded to full CHED shell) ---
    triangles = []
    for u, v in edge_pairs:
        common = [w for w in (adj[u] & adj[v]) if w > v]
        for w in common:
            triangles.append((u, v, w))

    for u, v, w in triangles:
        pu, pv, pw = patches[u], patches[v], patches[w]
        excl = pu["excl_idxs"] | pv["excl_idxs"] | pw["excl_idxs"]
        for eu, ev, ew in product(pu["elems"], pv["elems"], pw["elems"]):
            if eu["flip"] + ev["flip"] + ew["flip"] > 2:
                continue
            d12 = float(np.linalg.norm(eu["xyz"] - ev["xyz"]))
            d13 = float(np.linalg.norm(eu["xyz"] - ew["xyz"]))
            d23 = float(np.linalg.norm(ev["xyz"] - ew["xyz"]))
            if max(d12, d13, d23) > 5.85 or min(d12, d13, d23) < 2.35:
                continue
            for x0 in _trilaterate_3(eu["xyz"], eu["r0"], ev["xyz"], ev["r0"], ew["xyz"], ew["r0"]):
                # Fast His outward check
                ok = True
                for e in (eu, ev, ew):
                    if e["kind"] == "HIS":
                        oc, db, dp = _his_checks(x0, e)
                        if oc < 0.10 or dp > 52.0 or db > 52.0:
                            ok = False
                            break
                if not ok:
                    continue
                # Upgrade to include any 4th/5th compatible CHED patch within 2.95 A
                p_ids = [u, v, w]
                el_sel = [eu, ev, ew]
                excl_full = set(excl)
                for q in ptree.query_ball_point(x0, 5.5):
                    if q in p_ids:
                        continue
                    pq = patches[q]
                    best_eq = None
                    best_dev = 0.85
                    for eq in pq["elems"]:
                        dv = abs(float(np.linalg.norm(x0 - eq["xyz"])) - eq["r0"])
                        if dv < best_dev:
                            if eq["kind"] == "HIS":
                                oc, db, dp = _his_checks(x0, eq)
                                if oc < 0.15 or dp > 45.0 or db > 45.0:
                                    continue
                            best_dev = dv
                            best_eq = eq
                    if best_eq is not None:
                        p_ids.append(q)
                        el_sel.append(best_eq)
                        excl_full |= pq["excl_idxs"]

                x_ref = _polish_shell(x0, el_sel)
                dists = [float(np.linalg.norm(x_ref - e["xyz"])) for e in el_sel]
                devs = [abs(d - e["r0"]) for d, e in zip(dists, el_sel)]
                if max(devs) > 0.90:
                    continue
                # Hard clash filter against non-parent heavy atoms (< 1.95 A)
                near_a = atree.query_ball_point(x_ref, 2.05)
                if any(
                    i not in excl_full and float(np.linalg.norm(all_xyz[i] - x_ref)) < 1.90
                    for i in near_a
                ):
                    continue
                raw_witnesses.append(
                    {
                        "x": x_ref,
                        "elems": el_sel,
                        "patch_ids": tuple(sorted(p_ids)),
                        "excl": excl_full,
                        "k_init": 3,
                        "tau_cw": max(devs),
                    }
                )

    # --- 2. Order k=2 Circle Common Witnesses (for 2-ligand & CHED+Aux sites) ---
    thetas = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    cos_t = np.cos(thetas)[:, None]
    sin_t = np.sin(thetas)[:, None]

    for u, v in edge_pairs:
        pu, pv = patches[u], patches[v]
        # Skip O-only 2-ligand pairs (DD, DE, EE with k=2 alone are almost never specific Zn without C or H!)
        if pu["aa"] in ("D", "E") and pv["aa"] in ("D", "E"):
            continue
        excl = pu["excl_idxs"] | pv["excl_idxs"]
        best_pair_w = None
        best_pair_cost = 1e9

        for eu, ev in product(pu["elems"], pv["elems"]):
            if eu["flip"] + ev["flip"] > 1:
                continue
            if eu["bident"] or ev["bident"]:
                continue
            a1, r1 = eu["xyz"], eu["r0"]
            a2, r2 = ev["xyz"], ev["r0"]
            vec = a2 - a1
            d = float(np.linalg.norm(vec))
            if d < 2.45 or d > r1 + r2 + 0.70:
                continue
            ez = vec / d
            h = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
            h = float(np.clip(h, 0.2 * d, 0.8 * d))
            rc = math.sqrt(max(0.04, r1 * r1 - h * h))
            center_c = a1 + h * ez
            # Orthonormal basis perpendicular to ez
            ref = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            ex = _unit(np.cross(ez, ref))
            ey = np.cross(ez, ex)
            ring_pts = center_c[None, :] + rc * (
                cos_t * ex[None, :] + sin_t * ey[None, :]
            )  # (24, 3)

            for pt in ring_pts:
                cost = 0.0
                ok = True
                for e in (eu, ev):
                    if e["kind"] == "HIS":
                        oc, db, dp = _his_checks(pt, e)
                        if oc < 0.35 or dp > 36.0 or db > 36.0:
                            ok = False
                            break
                        cost += 0.04 * (dp + db)
                    elif e["kind"] == "CYS":
                        u_pt = _unit(pt - e["xyz"])
                        ang = math.degrees(
                            math.acos(float(np.clip(np.dot(u_pt, e["cb_vec"]), -1.0, 1.0)))
                        )
                        if ang < 82.0 or ang > 145.0:
                            ok = False
                            break
                        cost += 0.03 * abs(ang - 107.0)
                    elif e["kind"] == "COO":
                        oc = float(np.dot(_unit(pt - e["xyz"]), e["ray"]))
                        if oc < -0.1:
                            ok = False
                            break
                        cost += 0.5 * max(0.0, 0.5 - oc)
                if not ok:
                    continue

                near_a = atree.query_ball_point(pt, 2.55)
                non_p_dists = [
                    float(np.linalg.norm(all_xyz[i] - pt)) for i in near_a if i not in excl
                ]
                if non_p_dists and min(non_p_dists) < 2.25:
                    continue
                if non_p_dists:
                    cost += 2.0 * max(0.0, 2.55 - min(non_p_dists))

                # Check if any 3rd auxiliary donor sits on shell [1.90, 2.60] A
                aux_bonus = 0.0
                if aux_tree is not None:
                    aidx = aux_tree.query_ball_point(pt, 2.65)
                    for ai in aidx:
                        if aux_list[ai][3] in (pu["ruid"], pv["ruid"]):
                            continue
                        da = float(np.linalg.norm(aux_xyz[ai] - pt))
                        if 1.88 <= da <= 2.65:
                            aux_bonus = max(aux_bonus, 1.2 - abs(da - aux_list[ai][1]))
                tot_c = cost - aux_bonus + 0.4 * (eu["flip"] + ev["flip"])
                if tot_c < best_pair_cost:
                    best_pair_cost = tot_c
                    devs = [
                        abs(float(np.linalg.norm(pt - eu["xyz"])) - r1),
                        abs(float(np.linalg.norm(pt - ev["xyz"])) - r2),
                    ]
                    best_pair_w = {
                        "x": pt,
                        "elems": [eu, ev],
                        "patch_ids": (u, v),
                        "excl": set(excl),
                        "k_init": 2,
                        "tau_cw": max(devs),
                    }

        if best_pair_w is not None:
            raw_witnesses.append(best_pair_w)

    if not raw_witnesses:
        return np.zeros((0, 3)), [], []

    # --- 3. Deduplicate ultra-close witnesses (0.45 A) while recording vote density ---
    raw_pts = np.array([w["x"] for w in raw_witnesses], dtype=float)
    is_k3 = np.array([len(w["elems"]) >= 3 for w in raw_witnesses], dtype=bool)
    rtree = cKDTree(raw_pts)
    # Sort: prefer k>=3 first, then lower tau_cw, fewer flips
    order = sorted(
        range(len(raw_witnesses)),
        key=lambda i: (
            0 if len(raw_witnesses[i]["elems"]) >= 3 else 1,
            sum(e["flip"] for e in raw_witnesses[i]["elems"]),
            raw_witnesses[i]["tau_cw"],
        ),
    )
    taken = np.zeros(len(raw_witnesses), dtype=bool)
    kept_idx = []
    for i in order:
        if taken[i]:
            continue
        kept_idx.append(i)
        nbrs = rtree.query_ball_point(raw_pts[i], 0.45)
        taken[nbrs] = True

    k3_pts = raw_pts[is_k3] if is_k3.any() else np.zeros((0, 3))
    k3_tree = cKDTree(k3_pts) if len(k3_pts) else None

    # --- 4. Compute compact, rich CS-PPH + Stereochemical feature table ---
    out_pts = []
    out_feats = []
    out_motifs = []

    for idx in kept_idx:
        w = raw_witnesses[idx]
        x = w["x"]
        elems = w["elems"]
        pids = w["patch_ids"]
        excl = w["excl"]
        k = len(elems)

        # Upgrade check: any additional CHED residue within 2.95 A?
        near_p = ptree.query_ball_point(x, 5.2)
        ched_26, ched_29, ched_32 = set(), set(), set()
        aa_29 = []
        for q in near_p:
            pq = patches[q]
            dmin = min(
                float(np.linalg.norm(eq["xyz"] - x)) for eq in pq["elems"] if not eq["bident"]
            )
            if dmin <= 2.65:
                ched_26.add(q)
            if dmin <= 2.95:
                ched_29.add(q)
                aa_29.append(pq["aa"])
            if dmin <= 3.25:
                ched_32.add(q)

        motif_aa = sorted([patches[q]["aa"] for q in pids])
        motif_str = "".join(motif_aa)

        # Common-witness geometry and joint-support gaps
        dists = np.array([float(np.linalg.norm(x - e["xyz"])) for e in elems])
        radii = np.array([e["r0"] for e in elems])
        abs_devs = np.abs(dists - radii)
        tau_cw = float(np.max(abs_devs))
        rmsd_shell = float(np.sqrt(np.mean(abs_devs**2)))
        tau_pw = _pairwise_birth(elems)
        joint_gap = max(0.0, tau_cw - tau_pw)

        # Multi-witness spatial consensus (Metal3D density analog)
        v_05 = len(rtree.query_ball_point(x, 0.50))
        v_10 = len(rtree.query_ball_point(x, 1.00))
        v_20 = len(rtree.query_ball_point(x, 2.00))
        vk3_10 = len(k3_tree.query_ball_point(x, 1.00)) if k3_tree is not None else 0
        vk3_20 = len(k3_tree.query_ball_point(x, 2.00)) if k3_tree is not None else 0
        nbr_taus = [raw_witnesses[j]["tau_cw"] for j in rtree.query_ball_point(x, 1.00)]
        min_tau_10 = float(min(nbr_taus))
        mean_tau_10 = float(np.mean(nbr_taus))

        # Stereochemical angular metrics (ZincSight lone-pair physics internalized)
        his_db, his_dp, his_oc = [], [], []
        cys_dev, coo_dev = [], []
        for e in elems:
            if e["kind"] == "HIS":
                oc, db, dp = _his_checks(x, e)
                his_oc.append(oc)
                his_db.append(db)
                his_dp.append(dp)
            elif e["kind"] == "CYS":
                u_pt = _unit(x - e["xyz"])
                ang = math.degrees(math.acos(float(np.clip(np.dot(u_pt, e["cb_vec"]), -1.0, 1.0))))
                cys_dev.append(abs(ang - 107.0))
            elif e["kind"] == "COO":
                oc = float(np.dot(_unit(x - e["xyz"]), e["ray"]))
                coo_dev.append(max(0.0, 0.7 - oc))

        # Polyhedral angle geometry around x
        uvecs = np.array([_unit(e["xyz"] - x) for e in elems])
        vec_balance = float(np.linalg.norm(uvecs.sum(axis=0)) / k)
        pair_angs = [
            math.degrees(math.acos(float(np.clip(np.dot(uvecs[i], uvecs[j]), -1.0, 1.0))))
            for i in range(k)
            for j in range(i + 1, k)
        ]
        tet_dev_mean = float(np.mean([abs(a - 109.5) for a in pair_angs])) if pair_angs else 30.0
        min_pair_ang = float(min(pair_angs)) if pair_angs else 109.5

        # Auxiliary shell donors
        n_aux_25 = n_aux_29 = 0
        min_aux_dev = 1.5
        p_ruids = {patches[q]["ruid"] for q in pids}
        if aux_tree is not None:
            for ai in aux_tree.query_ball_point(x, 2.95):
                if aux_list[ai][3] in p_ruids:
                    continue
                da = float(np.linalg.norm(aux_xyz[ai] - x))
                min_aux_dev = min(min_aux_dev, abs(da - aux_list[ai][1]))
                if da <= 2.55:
                    n_aux_25 += 1
                if da <= 2.90:
                    n_aux_29 += 1

        # Steric clashes, protein residue count at 2.8A, burial & enclosure
        near_12 = atree.query_ball_point(x, 12.0)
        d_all = np.linalg.norm(all_xyz[near_12] - x[None, :], axis=1)
        prot_res_28 = len({atoms[near_12[j]]["ruid"] for j in np.where(d_all <= 2.80)[0]})
        prot_res_32 = len({atoms[near_12[j]]["ruid"] for j in np.where(d_all <= 3.20)[0]})

        non_excl_d = [float(d_all[j]) for j in np.where(d_all <= 4.5)[0] if near_12[j] not in excl]
        min_nonp_d = min(non_excl_d) if non_excl_d else 4.5
        clash_22 = sum(1 for d in non_excl_d if d < 2.20)
        clash_25 = sum(1 for d in non_excl_d if d < 2.50)

        carb_d = [
            float(d_all[j])
            for j in np.where(d_all <= 4.5)[0]
            if near_12[j] not in excl and atoms[near_12[j]]["elem"] == "C"
        ]
        min_carb_d = min(carb_d) if carb_d else 4.5

        mc_d = [
            float(d_all[j])
            for j in np.where(d_all <= 4.5)[0]
            if atoms[near_12[j]]["aname"] in ("CA", "C", "N")
        ]
        min_mc_d = min(mc_d) if mc_d else 4.5

        bur_4 = int((d_all <= 4.0).sum())
        bur_6 = int((d_all <= 6.0).sum())
        bur_8 = int((d_all <= 8.0).sum())
        bur_12 = len(near_12)

        # 3D directional pocket enclosure within 8A
        idx_8 = np.where(d_all <= 8.0)[0]
        if len(idx_8) > 0:
            vecs_8 = all_xyz[[near_12[j] for j in idx_8]] - x[None, :]
            norms_8 = np.linalg.norm(vecs_8, axis=1, keepdims=True)
            uvecs_8 = vecs_8 / np.maximum(norms_8, 1e-6)
            dots = SPHERE_DIRS @ uvecs_8.T  # (26, M)
            enclosure = float((dots.max(axis=1) > 0.75).mean())
        else:
            enclosure = 0.0

        # Sequence separation & zinc-finger motif flags
        seq_seps = []
        chains = {patches[q]["chain_uid"] for q in pids}
        for i_p in range(len(pids)):
            for j_p in range(i_p + 1, len(pids)):
                p1, p2 = patches[pids[i_p]], patches[pids[j_p]]
                if p1["chain_uid"] == p2["chain_uid"]:
                    seq_seps.append(abs(p1["resseq"] - p2["resseq"]))
        min_seq_sep = min(seq_seps) if seq_seps else 999
        zf_motif_count = sum(1 for s in seq_seps if s in (2, 3, 4, 5))

        # Triple support statistics in the 7.5 A pocket
        near_75 = [near_12[j] for j in np.where(d_all <= 7.5)[0]]
        (
            c2_nv,
            c2_ne,
            c2_ntri,
            c2_gap50,
            c2_gap90,
            c2_gapmax,
            triangle_support_delta,
            triangle_support_sum,
        ) = _local_witness_statistics(x, atoms, near_75)

        n_C = motif_aa.count("C")
        n_H = motif_aa.count("H")
        n_D = motif_aa.count("D")
        n_E = motif_aa.count("E")
        n_flip = sum(e["flip"] for e in elems)
        n_bident = sum(e["bident"] for e in elems)
        bfac_rel = float(np.mean([e["bfac"] for e in elems])) / max(5.0, med_bfac)
        occ_min = float(min(e["occ"] for e in elems))

        feat = [
            # Block A: CS-PPH Witness & Filtration
            float(k),
            float(w["k_init"]),
            tau_cw,
            tau_pw,
            joint_gap,
            rmsd_shell,
            float(np.min(dists)),
            float(np.max(dists)),
            math.log1p(v_05),
            math.log1p(v_10),
            math.log1p(v_20),
            math.log1p(vk3_10),
            math.log1p(vk3_20),
            min_tau_10,
            mean_tau_10,
            float(c2_nv),
            float(c2_ne),
            float(c2_ntri),
            c2_gap50,
            c2_gap90,
            c2_gapmax,
            triangle_support_delta,
            triangle_support_sum,
            # Block B: Stereochemical Coordination
            float(len(ched_26)),
            float(len(ched_29)),
            float(len(ched_32)),
            float(prot_res_28),
            float(prot_res_32),
            float(n_C),
            float(n_H),
            float(n_D),
            float(n_E),
            float((n_C + n_H) > 0),
            float((n_C + n_H) == 0),
            float(n_flip),
            float(n_bident),
            float(n_aux_25),
            float(n_aux_29),
            min_aux_dev,
            float(np.mean(his_db)) if his_db else -1.0,
            float(np.max(his_db)) if his_db else -1.0,
            float(np.mean(his_dp)) if his_dp else -1.0,
            float(np.max(his_dp)) if his_dp else -1.0,
            float(np.min(his_oc)) if his_oc else 1.0,
            float(np.mean(cys_dev)) if cys_dev else -1.0,
            float(np.mean(coo_dev)) if coo_dev else -1.0,
            vec_balance,
            tet_dev_mean,
            min_pair_ang,
            # Block C: Sequence, Steric & Pocket Enclosure
            float(min_seq_sep),
            float(zf_motif_count),
            float(len(chains)),
            min_nonp_d,
            min_carb_d,
            min_mc_d,
            float(clash_22),
            float(clash_25),
            float(bur_4),
            float(bur_6),
            float(bur_8),
            float(bur_12),
            enclosure,
            bfac_rel,
            occ_min,
        ]
        out_pts.append(x)
        out_feats.append(feat)
        out_motifs.append(motif_str)

    return np.asarray(out_pts, dtype=float), out_feats, out_motifs


FEATURE_NAMES = [
    "k",
    "k_init",
    "tau_cw",
    "tau_pw",
    "joint_gap",
    "rmsd_shell",
    "d_min",
    "d_max",
    "v_05",
    "v_10",
    "v_20",
    "vk3_10",
    "vk3_20",
    "min_tau_10",
    "mean_tau_10",
    "c2_nv",
    "c2_ne",
    "c2_ntri",
    "c2_gap50",
    "c2_gap90",
    "c2_gapmax",
    "triangle_support_delta",
    "triangle_support_sum",
    "ched_26",
    "ched_29",
    "ched_32",
    "prot_res_28",
    "prot_res_32",
    "n_C",
    "n_H",
    "n_D",
    "n_E",
    "has_CH",
    "only_DE",
    "n_flip",
    "n_bident",
    "n_aux_25",
    "n_aux_29",
    "min_aux_dev",
    "his_db_mean",
    "his_db_max",
    "his_dp_mean",
    "his_dp_max",
    "his_oc_min",
    "cys_dev_mean",
    "coo_dev_mean",
    "vec_balance",
    "tet_dev_mean",
    "min_pair_ang",
    "min_seq_sep",
    "zf_motif_count",
    "n_chains",
    "min_nonp_d",
    "min_carb_d",
    "min_mc_d",
    "clash_22",
    "clash_25",
    "bur_4",
    "bur_6",
    "bur_8",
    "bur_12",
    "enclosure",
    "bfac_rel",
    "occ_min",
]


def consolidate_predictions(pts, probs, cutoff, cluster_radius=2.5, power=2.0):
    """Metal3D + ZincSight unified site consolidation:
    Filter candidates >= cutoff, complete-linkage cluster within cluster_radius,
    and output probability^power-weighted center of mass + max cluster probability."""
    if len(pts) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    mask = probs >= cutoff
    if not mask.any():
        return np.zeros((0, 3)), np.zeros(0)
    sp = pts[mask]
    sc = probs[mask]
    if len(sp) == 1:
        return sp, sc
    cl = AgglomerativeClustering(
        n_clusters=None, linkage="complete", distance_threshold=cluster_radius
    ).fit(sp)
    out_p, out_s = [], []
    for cid in range(cl.n_clusters_):
        m = cl.labels_ == cid
        cp = sp[m]
        cs = sc[m]
        w = np.power(np.clip(cs, 1e-6, None), power)
        cm = np.average(cp, axis=0, weights=w)
        out_p.append(cm)
        out_s.append(float(np.max(cs)))
    order = np.argsort(-np.asarray(out_s))
    return np.asarray(out_p)[order], np.asarray(out_s)[order]


def evaluate_m3d_official(pred_dict, truth_dict, radius):
    """Point-site recovery with clustered FP counts, as for released Metal1D probes."""
    TP = 0
    fp_clusters = 0
    mad_min = []
    mad_all = []
    for pid, truth in truth_dict.items():
        sel = pred_dict.get(pid, np.zeros((0, 3)))
        if not len(sel):
            continue
        if len(truth):
            d = np.linalg.norm(sel[:, None, :] - truth[None, :, :], axis=2)  # (P, Z)
            site_has = (d < radius).any(axis=0)
            TP += int(site_has.sum())
            for zi in np.where(site_has)[0]:
                mad_min.append(float(d[:, zi].min()))
                mad_all.extend([float(x) for x in d[d[:, zi] < radius, zi]])
            pred_free = ~(d < radius).any(axis=1)
        else:
            pred_free = np.ones(len(sel), dtype=bool)
        left = sel[pred_free]
        if len(left) > 1:
            cl = AgglomerativeClustering(n_clusters=None, distance_threshold=radius).fit(left)
            fp_clusters += int(cl.labels_.max()) + 1
        elif len(left) == 1:
            fp_clusters += 1

    n_sites = sum(len(v) for v in truth_dict.values())
    n_pred = sum(len(pred_dict.get(pid, [])) for pid in truth_dict)
    P = TP / max(1, TP + fp_clusters)
    R = TP / max(1, n_sites)
    F1 = 2.0 * P * R / max(1e-9, P + R)
    return {
        "TP": int(TP),
        "FP": int(fp_clusters),
        "sites": int(n_sites),
        "preds": int(n_pred),
        "P": round(P, 4),
        "R": round(R, 4),
        "F1": round(F1, 4),
        "MAD_mean": round(float(np.mean(mad_min)), 3) if mad_min else None,
        "MAD_sd": round(float(np.std(mad_min)), 3) if mad_min else None,
        "MAD_median": round(float(np.median(mad_min)), 3) if mad_min else None,
        "MAD_all_mean": round(float(np.mean(mad_all)), 3) if mad_all else None,
    }


def evaluate_pr_auc_sitewise(raw_preds, truth_dict, radius, cluster_radius=2.5):
    """Compute PR-AUC on consolidated unique pocket candidates."""
    y_all, s_all = [], []
    # Consolidate with very low cutoff 0.002 so each physical pocket appears once
    for pid, truth in truth_dict.items():
        pts, sc = raw_preds[pid]
        c_pts, c_sc = consolidate_predictions(pts, sc, 0.002, cluster_radius=cluster_radius)
        if not len(c_pts):
            continue
        if len(truth):
            d = np.linalg.norm(c_pts[:, None, :] - truth[None, :, :], axis=2)
            # Match each prediction to nearest site; avoid counting duplicate hits on same site as multiple TPs
            used_sites = set()
            for pi in np.argsort(-c_sc):
                zi = int(np.argmin(d[pi]))
                if d[pi, zi] < radius and zi not in used_sites:
                    used_sites.add(zi)
                    y_all.append(1)
                elif d[pi, zi] >= radius:
                    y_all.append(0)
                else:
                    continue
                s_all.append(float(c_sc[pi]))
        else:
            for s in c_sc:
                y_all.append(0)
                s_all.append(float(s))

    n_sites = sum(len(v) for v in truth_dict.values())
    if not y_all or n_sites == 0:
        return 0.0, 0.0
    order = np.argsort(-np.asarray(s_all))
    y_sorted = np.asarray(y_all)[order]
    tp_cum = np.cumsum(y_sorted)
    fp_cum = np.cumsum(1 - y_sorted)
    prec = np.concatenate([[1.0], tp_cum / np.maximum(1, tp_cum + fp_cum)])
    rec = np.concatenate([[0.0], tp_cum / float(n_sites)])
    # Also sweep official clustered PR curve
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), [0.003, 0.005]]))
    pts_pr = [(0.0, 1.0)]
    for th in sorted(grid, reverse=True):
        pdict = {
            pid: consolidate_predictions(raw_preds[pid][0], raw_preds[pid][1], th, cluster_radius)[
                0
            ]
            for pid in truth_dict
        }
        m = evaluate_m3d_official(pdict, truth_dict, radius)
        if m["TP"] + m["FP"] > 0:
            pts_pr.append((m["R"], m["P"]))
    pts_pr.sort(key=lambda t: t[0])
    rs = np.array([t[0] for t in pts_pr])
    ps = np.array([t[1] for t in pts_pr])
    return round(float(auc(rec, prec)), 4), round(float(np.trapz(ps, rs)), 4)


def evaluate_hungarian_1to1(pred_dict, truth_dict, radius):
    """Exact 1-to-1 Hungarian evaluation matching evaluate_site_detection.py."""
    errors = []
    pred_cnt = ref_cnt = 0
    for pid, refs in truth_dict.items():
        preds = np.asarray(pred_dict.get(pid, np.zeros((0, 3)))).reshape(-1, 3)
        refs = np.asarray(refs).reshape(-1, 3)
        ref_cnt += len(refs)
        pred_cnt += len(preds)
        if not len(refs) or not len(preds):
            continue
        distances = cdist(refs, preds)
        penalty = (min(distances.shape) + 1) * radius
        i, j = linear_sum_assignment(np.where(distances <= radius, distances, penalty))
        sel = distances[i, j]
        errors.extend(sel[sel <= radius])
    matched = len(errors)
    return {
        "matched": int(matched),
        "predictions": int(pred_cnt),
        "references": int(ref_cnt),
        "P": round(matched / max(1, pred_cnt), 4),
        "R": round(matched / max(1, ref_cnt), 4),
        "F1": round(2.0 * matched / max(1, pred_cnt + ref_cnt), 4),
        "median_error_A": round(float(np.median(errors)), 3) if errors else None,
        "mean_error_A": round(float(np.mean(errors)), 3) if errors else None,
    }


# Bio.PDB exact reference site loader for Zenodo 59 test structures (authors' helpers.py)
_BIO_CACHE = {}


def bio_site_truth(pdb_path, min_res=None):
    from Bio.PDB import PDBParser
    import Bio.PDB

    key = str(pdb_path)
    if key not in _BIO_CACHE:
        _BIO_CACHE[key] = PDBParser(PERMISSIVE=True, QUIET=True).get_structure("X", key)
    struc = _BIO_CACHE[key]
    zincs = [a for a in struc.get_atoms() if a.name == "ZN"]
    if min_res is not None:
        atoms = Bio.PDB.Selection.unfold_entities(struc, "A")
        ns = Bio.PDB.NeighborSearch(atoms)
        kept = []
        for z in zincs:
            if z.get_occupancy() <= 0.5:
                continue
            close = ns.search(z.coord, 2.8)
            res_ids = {a.get_parent().get_id() for a in close if a.get_parent().get_id()[0] == " "}
            if len(res_ids) >= min_res:
                kept.append(z)
        zincs = kept
    return (
        np.asarray([list(z.get_coord()) for z in zincs], dtype=float).reshape(-1, 3)
        if zincs
        else np.zeros((0, 3))
    )


def _worker_featurize(item):
    split, pid, path = item
    t0 = time.time()
    pts, feats, motifs = generate_structure_candidates(path)
    tr_all = (
        bio_site_truth(path, None)
        if str(path).endswith(".pdb")
        else extract_zn_truth_cif(path, None)
    )
    tr_2 = bio_site_truth(path, 2) if str(path).endswith(".pdb") else extract_zn_truth_cif(path, 2)
    tr_3 = bio_site_truth(path, 3) if str(path).endswith(".pdb") else extract_zn_truth_cif(path, 3)
    return {
        "split": split,
        "pid": pid,
        "pts": pts,
        "feats": np.asarray(feats, dtype=np.float32)
        if feats
        else np.zeros((0, len(FEATURE_NAMES)), np.float32),
        "motifs": motifs,
        "tr_all": tr_all,
        "tr_2": tr_2,
        "tr_3": tr_3,
        "dt": round(time.time() - t0, 2),
    }


class EnsembleScorer:
    def __init__(self, seeds=(0, 1, 2)):
        self.seeds = seeds
        self.models = []
        self.motif_llr = {}
        self.prior_llr = 0.0

    def fit(self, X, motifs, y):
        import lightgbm as lgb

        # Compute motif log-odds strictly from training labels
        pos_c = Counter()
        neg_c = Counter()
        for m, yi in zip(motifs, y):
            if yi == 1:
                pos_c[m] += 1
            else:
                neg_c[m] += 1
        tot_p = max(1, sum(pos_c.values()))
        tot_n = max(1, sum(neg_c.values()))
        for m in set(pos_c) | set(neg_c):
            p_rate = (pos_c[m] + 1.0) / (tot_p + 20.0)
            n_rate = (neg_c[m] + 5.0) / (tot_n + 100.0)
            self.motif_llr[m] = math.log(p_rate / n_rate)

        X_aug = self._aug(X, motifs)
        self.models = []
        for s in self.seeds:
            m1 = lgb.LGBMClassifier(
                n_estimators=450,
                learning_rate=0.035,
                num_leaves=47,
                min_child_samples=25,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=s,
                n_jobs=4,
                verbose=-1,
            )
            m1.fit(X_aug, y)
            m2 = HistGradientBoostingClassifier(
                max_iter=350,
                learning_rate=0.04,
                max_leaf_nodes=47,
                min_samples_leaf=25,
                l2_regularization=2.0,
                random_state=s + 100,
            )
            m2.fit(X_aug, y)
            self.models.extend([m1, m2])
        return self

    def _aug(self, X, motifs):
        if len(X) == 0:
            return np.zeros((0, len(FEATURE_NAMES) + 1), dtype=np.float32)
        llr = np.array([self.motif_llr.get(m, -1.5) for m in motifs], dtype=np.float32)[:, None]
        return np.hstack([X, llr])

    def predict_proba(self, X, motifs):
        if len(X) == 0:
            return np.zeros(0, dtype=float)
        X_aug = self._aug(X, motifs)
        ps = [m.predict_proba(X_aug)[:, 1] for m in self.models]
        return np.mean(ps, axis=0)


def build_training_arrays(records, target_key="tr_2", pos_r=1.50, neg_r=4.50):
    Xs, ms, ys = [], [], []
    for r in records:
        pts, X, motifs, tr = r["pts"], r["feats"], r["motifs"], r[target_key]
        if len(pts) == 0:
            continue
        if len(tr) > 0:
            d = cKDTree(tr).query(pts)[0]
            pos = d <= pos_r
            neg = d >= neg_r
            keep = pos | neg
            if not keep.any():
                continue
            Xs.append(X[keep])
            ms.extend([motifs[i] for i in np.where(keep)[0]])
            ys.append(pos[keep].astype(int))
        else:
            Xs.append(X)
            ms.extend(motifs)
            ys.append(np.zeros(len(pts), dtype=int))
    return np.vstack(Xs), ms, np.concatenate(ys)


def main():
    WORK = WORK_ZN
    dirs = {
        "ion_train": "pdb_structures",
        "ion_val": "pdb_structures",
        "holdout32": "pdb_structures",
        "m3d_train": "metal3d_assemblies_train",
        "m3d_val": "metal3d_assemblies_val",
        "test59": "metal3d_testset",
    }
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "data").mkdir(parents=True, exist_ok=True)
    items = []
    for split, ids in verify_study_splits().items():
        suffix = ".pdb" if split == "test59" else ".cif.gz"
        for pid in ids:
            items.append((split, pid, DATA / "zinc" / dirs[split] / (pid + suffix)))

    nproc = int(os.environ.get("NPROC", "16"))
    print(f"Featurizing {len(items)} structures on {nproc} workers...", flush=True)
    t0 = time.time()
    by_split = defaultdict(list)
    with Pool(nproc) as pool:
        for rec in pool.imap_unordered(_worker_featurize, items):
            by_split[rec["split"]].append(rec)
    for k in by_split:
        by_split[k].sort(key=lambda r: r["pid"])
    print(
        f"Done featurizing in {time.time() - t0:.1f}s. Split counts:",
        {k: len(v) for k, v in by_split.items()},
        flush=True,
    )

    cache = WORK / "data/featurized_cache.pkl"
    with cache.open("wb") as fp:
        pickle.dump(dict(by_split), fp)
    print(f"Saved candidates and reference labels to {cache}")


if __name__ == "__main__":
    main()
