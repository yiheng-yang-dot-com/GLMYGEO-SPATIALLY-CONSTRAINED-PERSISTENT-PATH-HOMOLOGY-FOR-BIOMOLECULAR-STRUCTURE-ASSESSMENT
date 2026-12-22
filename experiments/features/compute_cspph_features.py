#!/usr/bin/env python
"""CS-PPH feature driver: parse structures -> build digraph -> features.

Usage: compute_cspph_features.py MANIFEST OUT_DIR [scope]
MANIFEST: lines 'structure_id<TAB>path[.pdb|.cif[.gz]]'
OUT_DIR: one parquet per structure + per-vertex gap npz.
scope: 'all' | 'pd' (protein-DNA interface + first shell)
"""

import os, sys, time, gzip, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cspph import core


def parse_atoms(path):
    import gemmi

    if path.endswith((".cif", ".cif.gz", ".mmcif", ".mmcif.gz")):
        st = gemmi.read_structure(path)
    else:
        st = gemmi.read_pdb(path)
    atoms = []
    model = st[0]
    i = 0
    for ch in model:
        try:
            pt = ch.get_polymer().check_polymer_type()
        except Exception:
            pt = None
        na = pt in (gemmi.PolymerType.Dna, gemmi.PolymerType.Rna, gemmi.PolymerType.DnaRnaHybrid)
        for res in ch:
            rn = res.name.strip().upper()
            if rn in core._NA_RESIDUES:
                mol = "na"
            elif pt is not None and not na:
                mol = "prot"
            else:
                mol = "na" if na else "prot"
            for at in res:
                if at.element.name.upper() == "H":
                    continue
                atoms.append(
                    core.Atom(
                        index=i,
                        element=at.element.name.upper(),
                        xyz=np.array([at.pos.x, at.pos.y, at.pos.z]),
                        chain=ch.name,
                        resid=int(res.seqid.num),
                        resname=rn,
                        name=at.name.strip().upper(),
                        mol=mol,
                    )
                )
                i += 1
    return atoms


def pd_scope(atoms, cutoff=4.5, shell=12.0):
    """Restrict PD digraph to the interface + first shell: atoms whose residue
    group has any atom within `cutoff` of the other molecule, plus residues
    within `shell` of those atoms."""
    from scipy.spatial import cKDTree

    na = [a for a in atoms if a.mol == "na"]
    pr = [a for a in atoms if a.mol == "prot"]
    if not na or not pr:
        return atoms
    Xna = np.array([a.xyz for a in na])
    Xpr = np.array([a.xyz for a in pr])
    tna, tpr = cKDTree(Xna), cKDTree(Xpr)
    lists = tna.query_ball_tree(tpr, cutoff)
    int_na = {i for i, l in enumerate(lists) if l}
    int_pr = {j for l in lists for j in l}
    int_pts = np.array([na[i].xyz for i in int_na] + [pr[i].xyz for i in int_pr])
    if not len(int_pts):
        return na + pr
    t = cKDTree(int_pts)
    keep = set()
    for k, a in enumerate(atoms):
        if t.query_ball_point(a.xyz, shell):
            keep.add(k)
    return [a for k, a in enumerate(atoms) if k in keep]


MAXWALL = int(os.environ.get("C2_MAXWALL", "1200"))  # per-structure wall s


class _BudgetExceeded(Exception):
    pass


def _alarm(signum, frame):
    raise _BudgetExceeded()


def process(sid, path, scope, reduced=False):
    atoms = parse_atoms(path)
    if scope == "pd":
        atoms = pd_scope(atoms)
    if reduced:
        _orig_js = core.joint_support_2path

        def _js(c1, c2, pos, elem, cache=None, max_sel=512):
            return _orig_js(c1, c2, pos, elem, cache=cache, max_sel=max_sel)

        core.joint_support_2path = _js
    try:
        vertices, label_of, edges, trunc = core.build_digraph(atoms, knn=6 if reduced else 12)
        pos = {a.index: a.xyz for a in atoms}
        elem = {a.index: a.element for a in atoms}
        feats, pv, info = core.compute_features(vertices, label_of, edges, pos, elem, atoms)
    finally:
        if reduced:
            core.joint_support_2path = _orig_js
    feats["structure_id"] = sid
    feats["n_atoms"] = len(atoms)
    feats["edges_truncated"] = trunc["edges_truncated"]
    feats["c2_reduced_scope"] = int(reduced)
    return sid, feats, pv


def _one(arg):
    sid, path, out_dir, scope = arg
    op = f"{out_dir}/{sid}.parquet"
    if os.path.exists(op):
        return None
    t0 = time.time()
    import signal

    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(MAXWALL)
    try:
        try:
            sid, feats, pv = process(sid, path, scope)
            red = 0
        except (_BudgetExceeded, MemoryError):
            sid, feats, pv = process(sid, path, scope, reduced=True)
            red = 1
    except Exception as e:
        return (sid, -1.0, f"{type(e).__name__}: {e}")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    try:
        pd.DataFrame([feats]).to_parquet(op)
        np.savez_compressed(
            f"{out_dir}/per_vertex/{sid}.npz", **{str(k): np.asarray(v) for k, v in pv.items()}
        )
    except Exception as e:
        return (sid, -1.0, f"{type(e).__name__}: {e}")
    dt = time.time() - t0
    return (
        sid,
        dt,
        feats["c2_n_vertices"],
        feats["c2_n_edges"],
        feats["c2_n_o2"],
        feats.get("c2_sel_truncated", 0),
        red,
    )


def main():
    manifest, out_dir = sys.argv[1], sys.argv[2]
    scope = sys.argv[3] if len(sys.argv) > 3 else "all"
    nproc = int(os.environ.get("NPROC", "1"))
    nproc = int(os.environ.get("NPROC_" + scope.upper(), nproc))
    if scope != "pd" and "NPROC_" + scope.upper() not in os.environ:
        nproc = min(nproc, 12)  # RNA/decoy models spike ~9G each; cap pool
    rows = [l.rstrip("\n").split("\t") for l in open(manifest) if l.strip()]
    rows.sort(key=lambda r: -os.path.getsize(r[1]) if os.path.exists(r[1]) else 0)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(out_dir + "/per_vertex", exist_ok=True)
    args = [(r[0], r[1], out_dir, scope) for r in rows]
    times = []
    work = (a for a in args if not os.path.exists(f"{out_dir}/{a[0]}.parquet"))
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    with ctx.Pool(nproc) as pool:
        for r in pool.imap_unordered(_one, work, chunksize=1):
            if r is None:
                continue
            if r[1] < 0:
                print(f"{r[0]} FAIL {r[2]}", flush=True)
            else:
                times.append(r[1])
                print(
                    f"{r[0]} ok {r[1]:.1f}s v={r[2]} e={r[3]} o2={r[4]} trunc={r[5]} red={r[6]}",
                    flush=True,
                )
    if times:
        t = np.array(times)
        print(
            f"DONE n={len(t)} median={np.median(t):.1f}s p95={np.quantile(t, 0.95):.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
