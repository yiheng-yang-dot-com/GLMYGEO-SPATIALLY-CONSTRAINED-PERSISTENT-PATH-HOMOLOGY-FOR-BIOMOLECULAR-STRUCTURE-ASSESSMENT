"""Score reference-blind site predictions on the 59 Metal3D structures.

The optional source archive is supporting_data.zip from Zenodo 7594085.
With no archive, reuse the deposited point predictions.
"""

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from Bio.PDB import PDBParser
from sklearn.cluster import AgglomerativeClustering

from evaluate_site_detection import RESULTS, match_errors
from holdout_uncertainty import shared_error, write_rows
from zinc_pipeline import evaluate_m3d_official


METAL3D_LEVELS = (0.75, 0.10, 0.25, 0.50, 0.90)
BASE = "supporting_data/data/"


def atom_coordinates(archive, name, atom):
    stream = io.StringIO(archive.read(BASE + name).decode())
    pdb = PDBParser(PERMISSIVE=True, QUIET=True).get_structure("protein", stream)
    return [a.coord.tolist() for a in pdb.get_atoms() if a.name == atom]


def cube(archive, pdb):
    """The Metal3D archive uses 1 Å steps and an origin in units of 1/1.89 Å."""
    with archive.open(BASE + f"metal3d/{pdb}.cube") as source:
        header = [source.readline().split() for _ in range(7)]
        origin = np.array(header[2][1:], float) / 1.89
        shape = tuple(int(x[0]) for x in header[3:6])
        np.testing.assert_allclose(np.array(header[3:6], float)[:, 1:], np.eye(3) * 1.89)
        probability = np.fromstring(source.read(), sep=" ").reshape(shape)
    indices = np.argwhere(probability > min(METAL3D_LEVELS))
    return origin + indices, probability[tuple(indices.T)]


def probes(points, probability, threshold):
    """Reproduce the released find_unique_sites rule without access to references."""
    keep = probability > threshold
    xyz, weights = points[keep], probability[keep]
    if len(xyz) <= 1:
        return xyz.tolist()
    groups = AgglomerativeClustering(
        n_clusters=None, linkage="complete", distance_threshold=7.0
    ).fit_predict(xyz)
    return [
        np.average(xyz[groups == i], axis=0, weights=weights[groups == i]).tolist()
        for i in np.unique(groups)
    ]


def extract(archive, ids):
    methods = {f"Metal3D {p:.2f}": {} for p in METAL3D_LEVELS}
    methods.update({"Metal1D 0.50": {}, "Metal1D 0.75": {}, "BioMetAll": {}})
    files = set(archive.namelist())
    for sid in ids:
        xyz, probability = cube(archive, sid)
        for p in METAL3D_LEVELS:
            methods[f"Metal3D {p:.2f}"][sid] = probes(xyz, probability, p)
        for level in (50, 75):
            name = f"metal1d/threshold_{level}/{sid}_PredictedSites.xyz"
            lines = archive.read(BASE + name).decode().splitlines()
            methods[f"Metal1D 0.{level}"][sid] = [
                list(map(float, line.split()[1:4])) for line in lines[2:] if line.strip()
            ]
        name = f"biometall/probes_{sid}.pdb"
        methods["BioMetAll"][sid] = (
            atom_coordinates(archive, name, "HE") if BASE + name in files else []
        )
    return methods


def counts(sid, ref, pred, rule, radius):
    if rule == "site":
        d = evaluate_m3d_official({sid: pred}, {sid: ref}, radius)
        distances = np.linalg.norm(ref[:, None, :] - pred[None, :, :], axis=2)
        matched = {i: row.min() for i, row in enumerate(distances) if np.any(row < radius)}
        if len(matched) != d["TP"]:
            raise ValueError(f"Site recovery differs for {sid}")
        return (d["TP"], d["FP"], len(ref)), matched
    matches = match_errors({sid: ref}, {sid: pred}, radius)
    return (len(matches), len(pred) - len(matches), len(ref)), {
        i: d for (_, i), d in matches.items()
    }


def assess(truth, predictions, rule, radius, samples):
    if truth.keys() != predictions.keys():
        raise ValueError("All calls must cover the original 59 structures")
    parts, errors = [], {}
    for sid, refs in truth.items():
        calls = np.asarray(predictions[sid], float).reshape(-1, 3)
        part, matched = counts(sid, np.asarray(refs, float).reshape(-1, 3), calls, rule, radius)
        parts.append(part)
        errors.update({(sid, i): d for i, d in matched.items()})
    totals = np.array(parts)
    tp, fp, n = totals.sum(axis=0)
    a, b, c = totals[samples].sum(axis=1).T
    f1 = 2 * a / (a + b + c)
    dist = list(errors.values())
    summary = dict(
        TP=tp,
        FP=fp,
        FN=n - tp,
        precision=tp / (tp + fp),
        recall=tp / n,
        F1=2 * tp / (tp + fp + n),
        mean_A=np.mean(dist),
        median_A=np.median(dist),
    )
    return summary, f1, errors


def benchmark(truth, methods):
    samples = np.random.default_rng(0).integers(len(truth), size=(10000, len(truth)))
    rows = []
    for rule, radius in (("site", 5), ("assignment", 5), ("assignment", 1)):
        first, ref_draw, ref_dist = assess(truth, methods["GLMYgeo"], rule, radius, samples)
        rows.append(dict(rule=rule, radius_A=radius, method="GLMYgeo", **first))
        for name, calls in methods.items():
            if name == "GLMYgeo":
                continue
            row, draw, distances = assess(truth, calls, rule, radius, samples)
            low, high = np.quantile(ref_draw - draw, [0.025, 0.975])
            rows.append(
                dict(
                    rule=rule,
                    radius_A=radius,
                    method=name,
                    **row,
                    delta_F1=first["F1"] - row["F1"],
                    delta_low=low,
                    delta_high=high,
                    **shared_error(ref_dist, distances, truth, samples),
                )
            )
    return rows


def main(source, output):
    truth = json.loads((RESULTS / "site_references.json").read_text())["tr_all"]
    if len(truth) != 59 or sum(map(len, truth.values())) != 189:
        raise ValueError("Unexpected Metal3D test split")
    output.mkdir(parents=True, exist_ok=True)
    name = "metal3d_probes.json"
    if source:
        with zipfile.ZipFile(source) as archive:
            methods = extract(archive, sorted(truth))
            for sid, refs in truth.items():
                checked = atom_coordinates(archive, f"testset/{sid}.pdb", "ZN")
                np.testing.assert_allclose(refs, checked, atol=1e-7, rtol=0)
        (output / name).write_text(json.dumps(methods, indent=2) + "\n")
    else:
        methods = json.loads((RESULTS / name).read_text())
    predictions = json.loads((RESULTS / "zinc_predictions.json").read_text())["metal3d_189_5A"]
    methods["GLMYgeo"] = {sid: p["xyz"] for sid, p in predictions.items()}
    write_rows(output / "metal3d_comparison.csv", benchmark(truth, methods))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Zenodo supporting_data.zip")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    main(args.source, args.output)
