#!/usr/bin/env python3
"""Compute RNA physics descriptors and within-target C4' similarity matrices.

The 9,805 structures include the CASP15 and CASP16 submissions and 1,502
rsRNASP training decoys. The training decoys additionally receive DFIRE-RNA,
rsRNASP and cgRNASP scores.
"""

import argparse
import os
import pickle
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, WORK  # noqa: E402

OUT = WORK / "rna"
RR = OUT / "base_tables"
POT_SRC = RR / "non_topology_baselines/src"
RNA_DATA = DATA / "rna"
DEC_ROOT = RNA_DATA / "rsrnasp_training_decoys/Training_decoy_set"
POT_COLUMNS = ["pot_DFIRE", "pot_rsRNASP", "pot_cgRNASP"]

VDW_RNA = {"C": 1.70, "N": 1.55, "O": 1.52, "P": 1.80}
RNA_RES = {
    "A",
    "C",
    "G",
    "U",
    "RA",
    "RC",
    "RG",
    "RU",
    "ADE",
    "CYT",
    "GUA",
    "URA",
    "DA",
    "DC",
    "DG",
    "DT",
}


def potential(command, sid, directory, output=None):
    env = dict(os.environ, DFIRE_RNA_HOME=str((POT_SRC / "DFIRE-RNA").resolve()))
    try:
        run = subprocess.run(
            command, cwd=directory, env=env, capture_output=True, text=True, timeout=180
        )
        allowed = (0,) if output is None else (0, 6)
        if run.returncode not in allowed:
            raise RuntimeError(f"exit {run.returncode}: {run.stderr[-500:]}")
        result = run.stdout if output is None else output.read_text()
        # Each executable writes the energy at the end of its output row.
        match = re.search(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$", result)
        if not match or not np.isfinite(value := float(match.group())):
            raise ValueError(f"No finite energy in {result[-200:]!r}")
        return value
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"Cannot score {sid} in {directory}: {exc}") from exc


def score_potentials_one(args):
    sid, pdb_path = args
    path = str(pdb_path.resolve())
    df = potential(["./bin/DFIRE_RNA", path], sid, POT_SRC / "DFIRE-RNA")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td).resolve()
        rs_out = tmp / "rs.txt"
        rs = potential(["./rsRNASP", path, str(rs_out)], sid, POT_SRC / "rsRNASP", rs_out)
        cg_in, cg_out = tmp / "cgin", tmp / "cg.txt"
        cg_in.mkdir()
        (cg_in / pdb_path.name).symlink_to(path)
        command = [
            "bash",
            "-c",
            'ulimit -s unlimited && exec ./cgRNASP "$1" 1 "$2"',
            "cgRNASP",
            f"{cg_in}/",
            str(cg_out),
        ]
        cg = potential(command, sid, POT_SRC / "cgRNASP/cgRNASP", cg_out)
    return sid, df, rs, cg


def extract_rna_physics_and_c4(args):
    sid, target_id, dataset, pdb_path = args
    pstr = str(pdb_path)
    try:
        st = gemmi.read_pdb(pstr) if pstr.endswith(".pdb") else gemmi.read_structure(pstr)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Cannot read {sid} at {pstr}: {exc}") from exc
    if not len(st):
        raise ValueError(f"No coordinate model for {sid} at {pstr}")

    atoms_xyz = []
    atoms_r = []
    atoms_res_idx = []
    atoms_kind = []  # 0=other, 1=base_NO, 2=base_C, 3=phos_O, 4=sugar
    c4_map = {}  # (chain, resseq) -> xyz
    p_pts = []
    o3_prev = None
    prev_chain = None
    prev_seq = None
    chain_breaks = 0
    bond_devs = []

    res_counter = 0
    for ch in st[0]:
        cname = ch.name.strip() or "A"
        for res in ch:
            rn = res.name.strip().upper()
            chosen = {}
            for a in res:
                if a.element.is_hydrogen:
                    continue
                an = a.name.strip().upper()
                if an not in chosen or a.occ > chosen[an].occ:
                    chosen[an] = a
            if not chosen:
                continue
            # Check C4' or P to confirm nucleotide
            if "C4'" not in chosen and "P" not in chosen and rn not in RNA_RES:
                continue

            if "C4'" in chosen:
                a = chosen["C4'"]
                c4_map[(cname, int(res.seqid.num))] = np.array(
                    [a.pos.x, a.pos.y, a.pos.z], dtype=np.float32
                )
            elif "P" in chosen:
                a = chosen["P"]
                c4_map[(cname, int(res.seqid.num))] = np.array(
                    [a.pos.x, a.pos.y, a.pos.z], dtype=np.float32
                )

            if "P" in chosen:
                ap = chosen["P"]
                pxyz = np.array([ap.pos.x, ap.pos.y, ap.pos.z], dtype=np.float32)
                p_pts.append(pxyz)
                if (
                    o3_prev is not None
                    and prev_chain == cname
                    and int(res.seqid.num) == prev_seq + 1
                ):
                    bd = float(np.linalg.norm(pxyz - o3_prev))
                    bond_devs.append(abs(bd - 1.60))
                    if bd > 2.30 or bd < 1.20:
                        chain_breaks += 1

            if "O3'" in chosen:
                ao = chosen["O3'"]
                o3_prev = np.array([ao.pos.x, ao.pos.y, ao.pos.z], dtype=np.float32)
                prev_chain = cname
                prev_seq = int(res.seqid.num)
            else:
                o3_prev = None

            for an, a in chosen.items():
                el = a.element.name.upper()
                if el not in VDW_RNA:
                    continue
                atoms_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                atoms_r.append(VDW_RNA[el])
                atoms_res_idx.append(res_counter)
                is_phos = an in ("P", "OP1", "OP2", "O1P", "O2P", "O5'", "O3'")
                is_sug = "'" in an and not is_phos
                if is_phos:
                    atoms_kind.append(3)
                elif is_sug:
                    atoms_kind.append(4)
                elif el in ("N", "O"):
                    atoms_kind.append(1)
                else:
                    atoms_kind.append(2)
            res_counter += 1

    n_nt = max(1, res_counter)
    n_at = len(atoms_xyz)
    if n_at < 5 or not c4_map:
        raise ValueError(f"Insufficient RNA coordinates for {sid} at {pstr}")

    X = np.asarray(atoms_xyz, dtype=np.float32)
    R = np.asarray(atoms_r, dtype=np.float32)
    res_id = np.asarray(atoms_res_idx, dtype=np.int32)
    kind = np.asarray(atoms_kind, dtype=np.int8)

    # Radius of gyration normalized by n_nt^(1/3)
    cen = X.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((X - cen) ** 2, axis=1))))
    rg_norm = rg / (n_nt ** (1.0 / 3.0))

    # Compute clash and contact counts using a 0.4 A clash buffer.
    if not np.isfinite(X).all():
        raise ValueError(f"Nonfinite coordinates for {sid} at {pstr}")
    tree = cKDTree(X)
    pairs = tree.query_pairs(r=4.2, output_type="ndarray")
    n_clash_04 = 0
    n_clash_08 = 0
    clash_energy = 0.0
    n_wc_hbond = 0
    n_base_stack = 0
    n_phos_repul = 0

    if len(pairs) > 0:
        i0, i1 = pairs[:, 0], pairs[:, 1]
        rsep = np.abs(res_id[i0] - res_id[i1])
        non_adj = rsep >= 2
        d = np.linalg.norm(X[i0] - X[i1], axis=1)
        rsum = R[i0] + R[i1]

        # Clashes on non-covalent pairs (either rsep>=2, or rsep==1 with d > 1.85 or non-backbone)
        valid_clash = non_adj | ((rsep == 1) & (d > 1.80) & ~((kind[i0] == 3) & (kind[i1] == 3)))
        ov = (rsum - 0.40) - d
        m04 = valid_clash & (ov > 0.0)
        n_clash_04 = int(m04.sum())
        n_clash_08 = int((valid_clash & (ov > 0.40)).sum())
        if m04.any():
            clash_energy = float(np.sum(ov[m04] ** 2))

        # Base-base polar H-bonds (rsep >= 2, kind==1 & kind==1, 2.5 <= d <= 3.5)
        k0, k1 = kind[i0], kind[i1]
        n_wc_hbond = int((non_adj & (k0 == 1) & (k1 == 1) & (d >= 2.45) & (d <= 3.50)).sum())
        # Base-base stacking contacts (rsep >= 1, base C/N/O, 3.2 <= d <= 4.1)
        is_b0 = (k0 == 1) | (k0 == 2)
        is_b1 = (k1 == 1) | (k1 == 2)
        n_base_stack = int(((rsep >= 1) & is_b0 & is_b1 & (d >= 3.20) & (d <= 4.10)).sum())
        # Phosphate-phosphate close repulsion (rsep >= 2, kind==3 & kind==3, d <= 4.2)
        n_phos_repul = int((non_adj & (k0 == 3) & (k1 == 3) & (d <= 4.20)).sum())

    # C4' pairwise contact density across distance shells (6, 10, 15, 22, 30 Å).
    c4_pts = np.array(list(c4_map.values()), dtype=np.float32)
    c4_shells = [0.0] * 5
    if len(c4_pts) >= 4:
        ct = cKDTree(c4_pts)
        for si, rad in enumerate((6.0, 10.0, 15.0, 22.0, 30.0)):
            cnt = len(ct.query_pairs(r=rad))
            c4_shells[si] = float(cnt) / float(n_nt)

    row = {
        "structure_id": sid,
        "target_id": target_id,
        "dataset": dataset,
        "phys_n_nt": float(n_nt),
        "phys_n_atoms_per_nt": float(n_at) / float(n_nt),
        "phys_rg_norm": rg_norm,
        "phys_clash04_per_nt": float(n_clash_04) / float(n_nt),
        "phys_clash08_per_nt": float(n_clash_08) / float(n_nt),
        "phys_clash_e_per_nt": clash_energy / float(n_nt),
        "phys_wc_hbond_per_nt": float(n_wc_hbond) / float(n_nt),
        "phys_stack_per_nt": float(n_base_stack) / float(n_nt),
        "phys_phos_rep_per_nt": float(n_phos_repul) / float(n_nt),
        "phys_chain_breaks_frac": float(chain_breaks) / float(n_nt),
        "phys_bond_dev_mean": float(np.mean(bond_devs)) if bond_devs else 0.0,
        "phys_bond_dev_max": float(np.max(bond_devs)) if bond_devs else 0.0,
        "phys_c4_s6": c4_shells[0],
        "phys_c4_s10": c4_shells[1],
        "phys_c4_s15": c4_shells[2],
        "phys_c4_s22": c4_shells[3],
        "phys_c4_s30": c4_shells[4],
    }
    return row, c4_map


def pairwise_c4_lddt(map_a, map_b):
    """C4' distance agreement with a 30 A neighborhood in the first model."""
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if len(common) < 4:
        # Fallback: ordinal alignment if residue lengths match
        if len(map_a) == len(map_b) and len(map_a) >= 4:
            ka = sorted(map_a.keys())
            kb = sorted(map_b.keys())
            Pa = np.array([map_a[k] for k in ka], dtype=np.float32)
            Pb = np.array([map_b[k] for k in kb], dtype=np.float32)
        else:
            return 0.0
    else:
        Pa = np.array([map_a[k] for k in common], dtype=np.float32)
        Pb = np.array([map_b[k] for k in common], dtype=np.float32)

    # For long chains use a stride of floor(n/220).
    if len(Pa) > 220:
        step = max(1, len(Pa) // 220)
        Pa = Pa[::step]
        Pb = Pb[::step]

    Da = np.linalg.norm(Pa[:, None, :] - Pa[None, :, :], axis=2)
    Db = np.linalg.norm(Pb[:, None, :] - Pb[None, :, :], axis=2)
    mask = (Da > 0.1) & (Da <= 30.0)
    tot = int(mask.sum())
    if tot == 0:
        return 0.0
    diff = np.abs(Da[mask] - Db[mask])
    score = 0.25 * (
        (diff < 1.0).mean() + (diff < 2.0).mean() + (diff < 4.0).mean() + (diff < 6.0).mean()
    )
    return float(score)


def compute_pool_lddt_matrix(item):
    key, sids_and_maps = item
    n = len(sids_and_maps)
    sids = [x[0] for x in sids_and_maps]
    maps = [x[1] for x in sids_and_maps]
    S = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            v = pairwise_c4_lddt(maps[i], maps[j])
            S[i, j] = v
            S[j, i] = v
    return key, sids, S


def manifest():
    columns = ["structure_id", "target_id", "dataset"]
    casp = pd.read_csv(RR / "model_level_tables/rna_candidate_manifest.csv", usecols=columns)
    decoys = pd.read_csv(OUT / "rsrnasp_decoy_labels.csv", usecols=columns)
    rows = pd.concat([casp, decoys], ignore_index=True)
    expected = {"CASP15": 1623, "CASP16": 6680, "rsRNASP": 1502}
    if (
        rows.isna().any().any()
        or not rows.structure_id.is_unique
        or rows.dataset.value_counts().to_dict() != expected
    ):
        raise ValueError(f"Incomplete or duplicate RNA manifests in {OUT}, expected {expected}")
    return rows[columns]


def structure_path(sid, target, dataset):
    if dataset == "rsRNASP":
        if not sid.startswith(target + "_"):
            raise ValueError(f"Unexpected decoy ID {sid} for {target}")
        return DEC_ROOT / target / f"{sid[len(target) + 1 :]}.pdb"
    return RNA_DATA / f"{dataset}_decoy" / target / f"{sid}.pdb"


def validate_physics(rows, physics, matrices):
    expected = rows.set_index("structure_id").sort_index()
    actual = physics.set_index("structure_id").sort_index()
    if not actual.index.is_unique or not actual[["target_id", "dataset"]].equals(expected):
        raise ValueError("RNA physics IDs or pools differ from the manifests")
    values = actual.filter(regex="^phys_")
    if values.shape[1] != 17 or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Incomplete RNA physics descriptors")
    groups = rows.groupby(["dataset", "target_id"])
    if matrices.keys() != groups.groups.keys():
        raise ValueError("RNA similarity pools differ from the manifests")
    for key, group in groups:
        ids, matrix = matrices[key]
        if (
            list(ids) != sorted(group.structure_id)
            or matrix.shape != (len(ids), len(ids))
            or not np.isfinite(matrix).all()
            or not np.array_equal(matrix.T, matrix)
            or not (matrix.diagonal() == 1).all()
        ):
            raise ValueError(f"Invalid C4' similarity matrix or ID order for {key}")


def compute_physics(items, workers):
    features = []
    by_pool = defaultdict(list)
    with Pool(workers) as pool:
        for row, coords in pool.imap(extract_rna_physics_and_c4, items, chunksize=8):
            features.append(row)
            key = row["dataset"], row["target_id"]
            by_pool[key].append((row["structure_id"], coords))
        print(f"Computing {len(by_pool)} C4' similarity matrices...", flush=True)
        tasks = [(key, sorted(entries)) for key, entries in by_pool.items()]
        matrices = {
            k: (ids, matrix) for k, ids, matrix in pool.imap(compute_pool_lddt_matrix, tasks)
        }
    return pd.DataFrame(features), matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-physics",
        action="store_true",
        help="Recompute physics and pool matrices from the PDB files.",
    )
    parser.add_argument(
        "--rebuild-potentials",
        action="store_true",
        help="Rescore the auxiliary decoys using three installed executables.",
    )
    args = parser.parse_args()
    workers = int(os.environ.get("NPROC", "28"))
    rows = manifest()
    decoys = rows[rows.dataset == "rsRNASP"]
    pot_file = OUT / "decoy_potentials.parquet"
    phys_file = OUT / "rna_physics_all.parquet"
    sim_file = OUT / "rna_pool_lddt_matrices.pkl"
    score = args.rebuild_potentials or not pot_file.exists()
    extract = args.rebuild_physics or not (phys_file.exists() and sim_file.exists())

    if score or extract:
        source = rows if extract else decoys
        items = [(*row, structure_path(*row)) for row in source.itertuples(index=False, name=None)]
        missing = [str(path) for *_, path in items if not path.is_file()]
        if missing:
            examples = "\n".join(missing[:5])
            raise FileNotFoundError(
                f"Missing {len(missing)} PDB files under {RNA_DATA}:\n{examples}"
            )

    if score:
        print(f"Scoring {len(decoys)} training decoys...", flush=True)
        paths = [(sid, path) for sid, _, ds, path in items if ds == "rsRNASP"]
        with Pool(workers) as pool:
            energies = pd.DataFrame(
                pool.map(score_potentials_one, paths), columns=["structure_id", *POT_COLUMNS]
            )
    else:
        energies = pd.read_parquet(pot_file)
    if (
        sorted(energies.structure_id) != sorted(decoys.structure_id)
        or not np.isfinite(energies[POT_COLUMNS].to_numpy()).all()
    ):
        raise ValueError(f"Incomplete decoy scores in {pot_file}. Use --rebuild-potentials.")

    if extract:
        print(f"Extracting RNA physics and C4' maps for {len(items)} models...", flush=True)
        physics, matrices = compute_physics(items, workers)
    else:
        physics = pd.read_parquet(phys_file)
        with sim_file.open("rb") as handle:
            matrices = pickle.load(handle)
    validate_physics(rows, physics, matrices)

    # Stage complete outputs before replacing any cached data.
    with tempfile.TemporaryDirectory(dir=OUT) as stage:
        outputs = []
        if score:
            energies.to_parquet(Path(stage) / pot_file.name, index=False)
            outputs.append(pot_file)
        if extract:
            physics.to_parquet(Path(stage) / phys_file.name, index=False)
            with (Path(stage) / sim_file.name).open("wb") as handle:
                pickle.dump(matrices, handle)
            outputs.extend([phys_file, sim_file])
        for dest in outputs:
            (Path(stage) / dest.name).replace(dest)
    print(
        f"Verified {len(physics)} physics rows, {len(matrices)} matrices and "
        f"{len(energies)} decoy scores in {OUT}."
    )


if __name__ == "__main__":
    main()
