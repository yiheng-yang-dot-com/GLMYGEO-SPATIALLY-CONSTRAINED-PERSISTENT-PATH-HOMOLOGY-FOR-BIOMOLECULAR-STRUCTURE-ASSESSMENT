"""Recover the fixed-cluster zinc coordinates and deposited metal contacts for PyMOL."""

import argparse
import json
from pathlib import Path

import gemmi
import numpy as np
from candidate_archive import load_candidates
from evaluate_site_detection import RESULTS
from fixed_coordinates import coordinate_pair
from scipy.spatial.distance import cdist

FIGURES = Path(__file__).resolve().parents[2] / "figures"


def contacts(structure, reference, refined, centroid):
    """Read the metal coordination records from the experimental mmCIF."""
    model = structure[0]
    protein, ligands = [], []
    for link in structure.connections:
        if link.type != gemmi.ConnectionType.MetalC:
            continue
        zinc, partner = model.find_cra(link.partner1), model.find_cra(link.partner2)
        if partner.atom.element.name == "Zn":
            zinc, partner = partner, zinc
        if zinc.atom.element.name != "Zn" or not np.allclose(
            zinc.atom.pos.tolist(), reference, atol=1e-6, rtol=0
        ):
            continue
        xyz = np.array(partner.atom.pos.tolist())
        distance = np.linalg.norm(xyz - reference)
        np.testing.assert_allclose(distance, link.reported_distance, atol=0.001, rtol=0)
        group = (
            protein
            if partner.residue.entity_type == gemmi.EntityType.Polymer
            else ligands
        )
        group.append(
            {
                "chain": partner.chain.name,
                "resi": partner.residue.seqid.num,
                "resn": partner.residue.name,
                "atom": partner.atom.name,
                "xyz": xyz.tolist(),
                "distance_A": float(distance),
                "refined_distance_A": float(np.linalg.norm(xyz - refined)),
                "centroid_distance_A": float(np.linalg.norm(xyz - centroid)),
            }
        )
    return protein, ligands


def donor_plane(donors, reference, refined, centroid):
    """Measure signed heights after prediction, orienting the normal toward Zn."""
    a, b, c = np.array([d["xyz"] for d in donors])
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal)
    if (reference - a) @ normal < 0:
        normal = -normal
    return {
        "normal": normal.tolist(),
        "reference_A": float((reference - a) @ normal),
        "refined_A": float((refined - a) @ normal),
        "centroid_A": float((centroid - a) @ normal),
    }


def sites(sid, references, refined, centroid):
    """Identify each displayed cluster after prediction, including out-of-radius centroids."""
    structure = gemmi.read_structure(str(FIGURES / f"{sid}.cif.gz"))
    ions = [a for a in structure[0].all() if a.atom.element.name == "Zn"]
    np.testing.assert_allclose(
        [a.atom.pos.tolist() for a in ions], references, atol=1e-6, rtol=0
    )
    nearest = cdist(references, refined).argmin(axis=1)
    np.testing.assert_array_equal(nearest, cdist(references, centroid).argmin(axis=1))
    rows = []
    for i, cluster in enumerate(nearest):
        ref, point, center = references[i], refined[cluster], centroid[cluster]
        protein, ligand = contacts(structure, ref, point, center)
        rows.append(
            {
                "ion": i + 1,
                "chain": ions[i].chain.name,
                "resi": ions[i].residue.seqid.num,
                "reference": ref.tolist(),
                "refined": point.tolist(),
                "centroid": center.tolist(),
                "refined_error_A": float(np.linalg.norm(point - ref)),
                "centroid_error_A": float(np.linalg.norm(center - ref)),
                "donors": protein,
                "ligand_donors": ligand,
                "donor_plane": donor_plane(protein, ref, point, center)
                if len(protein) == 3
                else None,
            }
        )
    return rows


def examples():
    records, controls = load_candidates()
    holdout = {r["pid"]: r for r in records["holdout32"]}
    report = json.loads((RESULTS / "zinc_full_report.json").read_text())
    weight = report["classifier_mix"]["fixed_second_weight"]["holdout"]
    params = report["validation"]["holdout_1A_max_f1"]
    result = {}
    with np.load(RESULTS / "candidate_scores.npz", allow_pickle=False) as scores:
        for sid in ("9g0j", "12um"):
            low, high = scores[sid]
            refined, centroid = coordinate_pair(
                holdout[sid]["pts"],
                controls["holdout32", sid][1],
                (1 - weight) * low + weight * high,
                params["cutoff"],
                params["cluster_r"],
            )
            result[sid] = sites(sid, holdout[sid]["tr_all"], refined, centroid)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    (output / "coordinate_examples.json").write_text(
        json.dumps(examples(), indent=2) + "\n"
    )
