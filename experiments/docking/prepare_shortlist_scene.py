"""Prepare the unbound 1AZP shortlist illustration from extracted FTDMP files.

Supply the extracted Protein-DNA directory. The reference is not needed for
the illustration. Ligand RMSDs are published annotations, not values measured
against the other pose in the panel.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/docking"
PROTEIN = {"N", "CA", "C", "O"}
DNA = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"}


def select_poses(source):
    reference = pd.read_csv(
        source / "rmsd_results.txt", sep=r"\s+", names=["structure_id", "ligand_rmsd"]
    )
    reference["structure_id"] = reference.structure_id.str.removesuffix(".pdb")
    # This release repeats the identical ranking block and its header.
    ranks = pd.read_csv(source / "scoring_results-ranks.txt", sep=r"\s+")
    ranks = ranks.loc[ranks.ID != "ID"].drop_duplicates()
    reference = reference.merge(ranks, left_on="structure_id", right_on="ID", validate="one_to_one")
    reference["official_rank"] = reference.relaxed_RJS_rank.astype(int)
    positions = pd.read_csv(RESULTS / "predictions.csv")
    direct = pd.read_parquet(RESULTS / "comparison_ranks.parquet")
    group = positions.loc[(positions["mode"] == "unbound") & (positions.target == "1AZP")]
    group = group.merge(direct, on=["structure_id", "mode", "target"], validate="one_to_one")
    group = group.merge(reference, on="structure_id", validate="one_to_one")
    if len(group) != 200 or not group.official_rank.eq(group.ftdmp_rank).all():
        raise ValueError("The official pose list or order differs from the archived list.")
    np.testing.assert_allclose(group.label_ligand_rmsd, group.ligand_rmsd, atol=1e-5, rtol=0)
    selected = {}
    for name, field in (("ftdmp", "ftdmp_rank"), ("direct", "descriptors_rank")):
        top = group.nsmallest(10, field)
        selected[name] = top.loc[top.ligand_rmsd.idxmin()]
    return selected


def backbone(path):
    records = {}
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom, chain, residue = line[12:16].strip(), line[21], int(line[22:26])
        if (chain == "A" and atom in PROTEIN) or (chain in ("B", "C") and atom in DNA):
            records[chain, residue, atom] = line
    return records


def coordinates(records, keys):
    return np.array([[float(records[key][i : i + 8]) for i in (30, 38, 46)] for key in keys])


def align(mobile, fixed):
    """Find a proper rigid transform on the 66 matched protein alpha carbons."""
    keys = [("A", n, "CA") for n in range(1, 67)]
    x, y = coordinates(mobile, keys), coordinates(fixed, keys)
    cx, cy = x.mean(axis=0), y.mean(axis=0)
    left, _, right = np.linalg.svd((x - cx).T @ (y - cy))
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    rotation = left @ right
    fitted = (x - cx) @ rotation + cy
    error = np.sqrt(np.mean(np.sum((fitted - y) ** 2, axis=1)))
    return (coordinates(mobile, mobile) - cx) @ rotation + cy, error


def save_backbone(path, records, xyz):
    lines = []
    last_chain = None
    for (key, line), point in zip(records.items(), xyz):
        if last_chain and key[0] != last_chain:
            lines.append("TER")
        last_chain = key[0]
        coords = "".join(f"{value:8.3f}" for value in point)
        lines.append(line[:30] + coords + line[54:].rstrip())
    path.write_text("\n".join([*lines, "TER", "END", ""]), encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Extracted Protein-DNA directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.release / "Unbound_docking/1AZP"
    poses = select_poses(source)
    records = {
        name: backbone(source / "relaxed_top_complexes" / f"{pose.structure_id}.pdb")
        for name, pose in poses.items()
    }
    fixed = records["ftdmp"]
    if records["direct"].keys() != fixed.keys():
        raise ValueError("The two candidate backbones have different atom identifiers.")
    moving, error = align(records["direct"], fixed)
    args.output.mkdir(parents=True, exist_ok=True)
    save_backbone(args.output / "ftdmp.pdb", fixed, coordinates(fixed, fixed))
    save_backbone(args.output / "direct.pdb", records["direct"], moving)
    rows = [
        {
            "file": name + ".pdb",
            "structure_id": pose.structure_id,
            "direct_rank": pose.descriptors_rank,
            "ftdmp_rank": pose.ftdmp_rank,
            "vote_rank": pose.descriptor_vote_rank,
            "published_ligand_rmsd": pose.ligand_rmsd,
        }
        for name, pose in poses.items()
    ]
    pd.DataFrame(rows).to_csv(args.output / "poses.csv", index=False)
    print(f"Protein fit over 66 alpha carbons: {error:.6f} angstrom")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
