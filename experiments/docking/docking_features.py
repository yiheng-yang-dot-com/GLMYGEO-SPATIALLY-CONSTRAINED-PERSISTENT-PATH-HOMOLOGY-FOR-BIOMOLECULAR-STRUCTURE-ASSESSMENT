#!/usr/bin/env python3
"""Compute per-pool (200x200) CS-PPH Common-Witness Interface Similarity Matrices,
Receptor-Aligned DNA Pose RMSD Matrices, and Physical Protein-DNA Interface Energies.

Strictly unsupervised / label-free on candidate coordinates only.
Usage: docking_features.py START_IDX END_IDX
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from paths import DATA, WORK, REPO  # noqa: E402
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import glob
import math
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SRC = DATA / "docking/ftdmp_release/Protein-DNA"
OUT = WORK / "docking/pools"
OUT.mkdir(parents=True, exist_ok=True)

DNA_RES = {"DA", "DT", "DG", "DC", "DU", "DI", "DN", "A", "C", "G", "T", "U", "I"}
POS_AA = {"LYS", "ARG", "HIS", "HIP"}
NEG_AA = {"ASP", "GLU"}
POLAR_AA = {"ASN", "GLN", "SER", "THR", "TYR", "TRP"}
AROM_AA = {"PHE", "TYR", "TRP", "HIS"}
HYDRO_AA = {"ALA", "VAL", "LEU", "ILE", "MET", "PRO", "PHE", "TRP"}
VDW_R = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}


def meb3_radius(a, b, c):
    ab = float(np.linalg.norm(a - b))
    bc = float(np.linalg.norm(b - c))
    ca = float(np.linalg.norm(c - a))
    s0, s1, s2 = sorted((ab, bc, ca))
    if s2 * s2 >= s0 * s0 + s1 * s1 - 1e-9:
        return 0.5 * s2
    p = 0.5 * (ab + bc + ca)
    area2 = p * (p - ab) * (p - bc) * (p - ca)
    if area2 <= 1e-12:
        return 0.5 * s2
    return (ab * bc * ca) / (4.0 * math.sqrt(area2))


def kabsch_align(P, Q):
    """Align P onto Q (both Nx3), return rotation R, translation t such that P @ R + t ~ Q."""
    cp = P.mean(axis=0)
    cq = Q.mean(axis=0)
    X = P - cp
    Y = Q - cq
    H = X.T @ Y
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0])
    R = U @ S @ Vt
    t = cq - cp @ R
    return R, t


def parse_one_pdb(path):
    sid = Path(path).stem
    st = gemmi.read_pdb(str(path))
    model = st[0]

    prot_atoms = []  # (xyz, elem, aname, rname, rkey)
    dna_atoms = []  # (xyz, elem, aname, rname, rkey)
    ca_map = {}  # rkey -> xyz
    dna_bb = {}  # rkey -> xyz (C4' or P)

    for ch in model:
        try:
            pt = ch.get_polymer().check_polymer_type()
        except Exception:
            pt = None
        for res in ch:
            rn = res.name.strip().upper()
            if rn in ("HOH", "WAT", "DOD"):
                continue
            is_dna = (pt in (gemmi.PolymerType.Dna, gemmi.PolymerType.DnaRnaHybrid)) or (
                rn in DNA_RES
            )
            rkey = f"{ch.name}:{res.seqid.num}{str(res.seqid.icode).strip()}"
            for at in res:
                if at.element.is_hydrogen:
                    continue
                el = at.element.name.upper()
                an = at.name.strip().upper()
                xyz = np.array([at.pos.x, at.pos.y, at.pos.z], dtype=np.float32)
                if is_dna:
                    dna_atoms.append((xyz, el, an, rn, rkey))
                    if an == "C4'" or (an == "P" and rkey not in dna_bb):
                        dna_bb[rkey] = xyz
                else:
                    prot_atoms.append((xyz, el, an, rn, rkey))
                    if an == "CA":
                        ca_map[rkey] = xyz

    if not prot_atoms or not dna_atoms:
        return {"sid": sid, "ok": False}

    P_xyz = np.array([a[0] for a in prot_atoms], dtype=np.float32)
    D_xyz = np.array([a[0] for a in dna_atoms], dtype=np.float32)
    dtree = cKDTree(D_xyz)
    ptree = cKDTree(P_xyz)

    # All atom pairs <= 6.0 A for physics, <= 4.5 A for contact/witness sets
    pairs_6 = ptree.query_ball_tree(dtree, 6.0)

    c_weights = {}  # (prkey, drkey) -> contact weight
    w_weights = {2.2: {}, 2.8: {}, 3.4: {}}

    elec_phos = 0.0
    elec_repul = 0.0
    hbond_base = 0.0
    hbond_bb = 0.0
    arom_stack = 0.0
    lj_attr = 0.0
    clash_pen = 0.0
    n_clash_hard = 0
    n_contacts_35 = 0
    n_contacts_45 = 0
    buried_shell = 0.0

    p_contact_d = defaultdict_list = {}
    d_contact_p = {}

    for pi, d_list in enumerate(pairs_6):
        if not d_list:
            continue
        px, pel, pan, prn, prk = prot_atoms[pi]
        pr_vdw = VDW_R.get(pel, 1.70)
        is_pos = (prn in POS_AA) and (pan in ("NZ", "NH1", "NH2", "NE", "ND1", "NE2"))
        is_neg = (prn in NEG_AA) and (pan in ("OD1", "OD2", "OE1", "OE2"))
        is_pol = pel in ("N", "O")
        is_aro = (prn in AROM_AA) and (pan not in ("N", "CA", "C", "O", "CB"))

        for di in d_list:
            dx, delm, dan, drn, drk = dna_atoms[di]
            d = float(np.linalg.norm(px - dx))
            if d < 1e-3:
                continue
            dr_vdw = VDW_R.get(delm, 1.70)
            r_sum = pr_vdw + dr_vdw

            is_phos = dan in ("OP1", "OP2", "O1P", "O2P", "P", "O5'", "O3'")
            is_sugar = "'" in dan and not is_phos
            is_base = not is_phos and not is_sugar

            # Soft 6-12 steric & contact area proxy
            overlap = r_sum - d
            if overlap > 0.35:
                clash_pen += (overlap - 0.35) ** 2
                if overlap > 0.65:
                    n_clash_hard += 1
            if d <= r_sum + 1.2:
                # Smooth contact weight (Voronoi contact area surrogate)
                w_area = max(0.0, 1.0 - max(0.0, d - r_sum) / 1.2)
                buried_shell += w_area
                lj_attr -= w_area * (1.15 if (pel in ("N", "O") and delm in ("N", "O")) else 1.0)

            # Electrostatics & H-bond specificity
            if is_pos and is_phos:
                elec_phos -= 1.0 / max(2.6, d)
            elif is_neg and is_phos:
                elec_repul += 1.0 / max(2.8, d)

            if d <= 3.7 and is_pol and delm in ("N", "O"):
                hb = max(0.0, (3.7 - d) / 1.0)
                if is_base:
                    hbond_base -= hb * (1.4 if prn in ("ARG", "ASN", "GLN", "LYS") else 1.0)
                elif is_phos:
                    hbond_bb -= hb

            if d <= 4.5 and is_aro and is_base and delm in ("C", "N"):
                arom_stack -= max(0.0, (4.5 - d) / 1.5)

            if d <= 3.5:
                n_contacts_35 += 1
            if d <= 4.5:
                n_contacts_45 += 1
                pair_k = (prk, drk)
                cw = max(0.1, 4.5 - d)
                c_weights[pair_k] = c_weights.get(pair_k, 0.0) + cw
                p_contact_d.setdefault(pi, []).append(di)
                d_contact_p.setdefault(di, []).append(pi)

    # Ordered 2-paths p - d - p' and d - p - d' with Common-Witness MEB radius
    for di, plist in d_contact_p.items():
        if len(plist) < 2:
            continue
        dx = dna_atoms[di][0]
        drk = dna_atoms[di][4]
        plist_c = plist[:16]
        for a_i in range(len(plist_c)):
            p1 = plist_c[a_i]
            x1, rk1 = prot_atoms[p1][0], prot_atoms[p1][4]
            for b_i in range(a_i + 1, len(plist_c)):
                p2 = plist_c[b_i]
                x2, rk2 = prot_atoms[p2][0], prot_atoms[p2][4]
                if float(np.linalg.norm(x1 - x2)) > 4.8:
                    continue
                rad = meb3_radius(x1, dx, x2)
                for tau in (2.2, 2.8, 3.4):
                    if rad <= tau:
                        wt = max(0.1, tau - rad + 0.2)
                        w_weights[tau][(rk1, drk)] = w_weights[tau].get((rk1, drk), 0.0) + wt
                        w_weights[tau][(rk2, drk)] = w_weights[tau].get((rk2, drk), 0.0) + wt

    for pi, dlist in p_contact_d.items():
        if len(dlist) < 2:
            continue
        px = prot_atoms[pi][0]
        prk = prot_atoms[pi][4]
        dlist_c = dlist[:16]
        for a_i in range(len(dlist_c)):
            d1 = dlist_c[a_i]
            x1, rk1 = dna_atoms[d1][0], dna_atoms[d1][4]
            for b_i in range(a_i + 1, len(dlist_c)):
                d2 = dlist_c[b_i]
                x2, rk2 = dna_atoms[d2][0], dna_atoms[d2][4]
                if float(np.linalg.norm(x1 - x2)) > 4.8:
                    continue
                rad = meb3_radius(x1, px, x2)
                for tau in (2.2, 2.8, 3.4):
                    if rad <= tau:
                        wt = max(0.1, tau - rad + 0.2)
                        w_weights[tau][(prk, rk1)] = w_weights[tau].get((prk, rk1), 0.0) + wt
                        w_weights[tau][(prk, rk2)] = w_weights[tau].get((prk, rk2), 0.0) + wt

    n_res_iface = len({k[0] for k in c_weights})
    n_dna_iface = len({k[1] for k in c_weights})
    tot_phys_e = (
        1.8 * elec_phos
        + 1.2 * elec_repul
        + 2.2 * hbond_base
        + 1.1 * hbond_bb
        + 0.6 * arom_stack
        + 0.25 * lj_attr
        + 3.0 * clash_pen
    )
    e_density = tot_phys_e / max(10.0, buried_shell)

    phys = {
        "structure_id": sid,
        "ph_elec_phos": elec_phos,
        "ph_elec_repul": elec_repul,
        "ph_elec_net": elec_phos + elec_repul,
        "ph_hbond_base": hbond_base,
        "ph_hbond_bb": hbond_bb,
        "ph_hbond_ratio_base": (-hbond_base) / max(1e-3, -hbond_base - hbond_bb),
        "ph_arom_stack": arom_stack,
        "ph_lj_attr": lj_attr,
        "ph_clash_pen": clash_pen,
        "ph_n_clash_hard": float(n_clash_hard),
        "ph_buried_shell": buried_shell,
        "ph_n_c35": float(n_contacts_35),
        "ph_n_c45": float(n_contacts_45),
        "ph_n_prot_res": float(n_res_iface),
        "ph_n_dna_res": float(n_dna_iface),
        "ph_tot_energy": tot_phys_e,
        "ph_e_density": e_density,
        "ph_n_w22": float(len(w_weights[2.2])),
        "ph_n_w28": float(len(w_weights[2.8])),
        "ph_n_w34": float(len(w_weights[3.4])),
        "ph_w28_frac": float(len(w_weights[2.8])) / max(1.0, float(len(c_weights))),
    }

    return {
        "sid": sid,
        "ok": True,
        "ca_map": ca_map,
        "dna_bb": dna_bb,
        "C": c_weights,
        "W": w_weights,
        "phys": phys,
    }


def _wjacc_matrix(dicts):
    n = len(dicts)
    all_keys = sorted({k for d in dicts for k in d})
    if not all_keys:
        return np.eye(n, dtype=np.float32)
    kmap = {k: idx for idx, k in enumerate(all_keys)}
    M = np.zeros((n, len(all_keys)), dtype=np.float32)
    for i, d in enumerate(dicts):
        for k, v in d.items():
            M[i, kmap[k]] = v
    # Vectorized weighted Jaccard in chunks
    S = np.eye(n, dtype=np.float32)
    for i in range(n):
        mi = M[i]
        inter = np.minimum(mi[None, :], M[i + 1 :]).sum(axis=1)
        union = np.maximum(mi[None, :], M[i + 1 :]).sum(axis=1)
        val = np.where(union > 1e-8, inter / np.maximum(union, 1e-8), 0.0)
        S[i, i + 1 :] = val
        S[i + 1 :, i] = val
    return S


def process_one_pool(mode, target, pdb_paths):
    nproc = int(os.environ.get("NPROC", "16"))
    with Pool(nproc) as pool:
        recs = pool.map(parse_one_pdb, pdb_paths)

    recs = [r for r in recs if r["ok"]]
    n = len(recs)
    sids = [r["sid"] for r in recs]

    # Align receptor CA onto candidate 0 and compute pairwise DNA backbone RMSD matrix (n x n)
    ca_keys = sorted(
        set.intersection(
            *(set(r["ca_keys"] if "ca_keys" in r else r["ca_map"].keys()) for r in recs)
        )
    )
    dna_keys = sorted(set.intersection(*(set(r["dna_bb"].keys()) for r in recs)))

    R_dna = np.full((n, n), 30.0, dtype=np.float32)
    np.fill_diagonal(R_dna, 0.0)
    if len(ca_keys) >= 4 and len(dna_keys) >= 3:
        ref_ca = np.array([recs[0]["ca_map"][k] for k in ca_keys], dtype=np.float64)
        dna_aligned = np.zeros((n, len(dna_keys), 3), dtype=np.float32)
        for i, r in enumerate(recs):
            P_ca = np.array([r["ca_map"][k] for k in ca_keys], dtype=np.float64)
            D_pts = np.array([r["dna_bb"][k] for k in dna_keys], dtype=np.float64)
            if i == 0 or float(np.max(np.abs(P_ca - ref_ca))) < 0.05:
                dna_aligned[i] = D_pts.astype(np.float32)
            else:
                Rot, tr = kabsch_align(P_ca, ref_ca)
                dna_aligned[i] = (D_pts @ Rot + tr).astype(np.float32)
        flat = dna_aligned.reshape(n, -1)
        sq = np.sum(flat * flat, axis=1)
        dist2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (flat @ flat.T))
        R_dna = np.sqrt(dist2 / float(len(dna_keys))).astype(np.float32)
        np.fill_diagonal(R_dna, 0.0)

    S_C = _wjacc_matrix([r["C"] for r in recs])
    S_W22 = _wjacc_matrix([r["W"][2.2] for r in recs])
    S_W28 = _wjacc_matrix([r["W"][2.8] for r in recs])
    S_W34 = _wjacc_matrix([r["W"][3.4] for r in recs])

    # Unsupervised funnel density features from R_dna and S_W28
    k5 = np.exp(-0.5 * (R_dna / 5.0) ** 2) - np.eye(n, dtype=np.float32)
    k10 = np.exp(-0.5 * (R_dna / 10.0) ** 2) - np.eye(n, dtype=np.float32)
    phys_rows = []
    for i, r in enumerate(recs):
        row = dict(r["phys"])
        row["mode"] = mode
        row["target"] = target
        row["ph_funnel_5A"] = float(k5[i].sum())
        row["ph_funnel_10A"] = float(k10[i].sum())
        row["ph_cw_funnel"] = float((S_W28[i] * k10[i]).sum())
        phys_rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(phys_rows).to_parquet(OUT / f"phys_{mode}_{target}.parquet", index=False)
    with open(OUT / f"sim_{mode}_{target}.pkl", "wb") as fp:
        pickle.dump(
            {
                "mode": mode,
                "target": target,
                "sids": sids,
                "R_dna": R_dna,
                "S_C": S_C,
                "S_W22": S_W22,
                "S_W28": S_W28,
                "S_W34": S_W34,
            },
            fp,
        )
    return mode, target, n


def main():
    a0, a1 = int(sys.argv[1]), int(sys.argv[2])
    jobs = []
    for mdir in ("Bound_docking", "Unbound_docking"):
        mode = "bound" if mdir.startswith("Bound") else "unbound"
        for tgt in sorted(os.listdir(SRC / mdir)):
            d = SRC / mdir / tgt / "relaxed_top_complexes"
            pdbs = sorted(glob.glob(str(d / "*.pdb")))
            if pdbs:
                jobs.append((mode, tgt, pdbs))
    for mode, tgt, pdbs in jobs[a0:a1]:
        op = OUT / f"sim_{mode}_{tgt}.pkl"
        if op.exists():
            print(f"cached {mode}/{tgt}", flush=True)
            continue
        m, t, n = process_one_pool(mode, tgt, pdbs)
        print(f"done {m}/{t}: {n} poses", flush=True)


if __name__ == "__main__":
    main()
