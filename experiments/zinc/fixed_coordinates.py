"""Compare coordinate readouts while preserving scores and cluster membership."""

import argparse
import json
from pathlib import Path

import numpy as np
from candidate_archive import load_candidates
from evaluate_site_detection import RESULTS, match_errors
from holdout_uncertainty import shared_error, write_rows
from metal3d_comparison import assess
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering

# Prediction key, validation setting, split, reference selection, metric, radius.
PROTOCOLS = (
    ("metal3d_189_5A", "metal3d_5A_precision_ge_0.935", "test59", "tr_all", "site", 5),
    ("zincsight_86_2A", "zincsight_2A_max_f1", "test59", "tr_3", "site", 2),
    ("holdout_32_1A", "holdout_1A_max_f1", "holdout32", "tr_all", "assignment", 1),
)


def coordinate_pair(points, centroids, scores, cutoff, cluster_r):
    """Cluster the refined candidates once, then change only their coordinates."""
    if points.shape != centroids.shape or len(points) != len(scores):
        raise ValueError("Candidate coordinates and probabilities must be aligned")
    keep = scores >= cutoff
    x, y, p = points[keep], centroids[keep], scores[keep]
    if len(x) < 2:
        return x, y
    labels = AgglomerativeClustering(
        n_clusters=None, linkage="complete", distance_threshold=cluster_r
    ).fit_predict(x)
    pairs = []
    maxima = []
    for label in np.unique(labels):
        mask = labels == label
        weights = np.power(np.clip(p[mask], 1e-6, None), 2.0)
        pairs.append([np.average(z[mask], axis=0, weights=weights) for z in (x, y)])
        maxima.append(p[mask].max())
    ordered = np.asarray(pairs)[np.argsort(-np.asarray(maxima))]
    return ordered[:, 0], ordered[:, 1]


def compare(truth, refined, centroid, rule, radius):
    samples = np.random.default_rng(0).integers(len(truth), size=(10000, len(truth)))
    a, draws_a, errors_a = assess(truth, refined, rule, radius, samples)
    b, draws_b, errors_b = assess(truth, centroid, rule, radius, samples)
    keys = sorted(errors_a.keys() & errors_b.keys())
    x, y = np.array([(errors_a[key], errors_b[key]) for key in keys]).T
    low, high = np.quantile(draws_a - draws_b, [0.025, 0.975])
    return dict(
        structures=len(truth),
        references=sum(map(len, truth.values())),
        calls=sum(map(len, refined.values())),
        GLMYgeo_TP=a["TP"],
        GLMYgeo_FP=a["FP"],
        GLMYgeo_F1=a["F1"],
        centroid_TP=b["TP"],
        centroid_FP=b["FP"],
        centroid_F1=b["F1"],
        delta_F1=a["F1"] - b["F1"],
        delta_low=low,
        delta_high=high,
        GLMYgeo_only=len(errors_a.keys() - errors_b.keys()),
        centroid_only=len(errors_b.keys() - errors_a.keys()),
        **shared_error(errors_a, errors_b, truth, samples),
        GLMYgeo_shared_median_A=np.median(x),
        centroid_shared_median_A=np.median(y),
        GLMYgeo_closer=(x < y).sum(),
        centroid_closer=(y < x).sum(),
    )


def ion_rows(truth, refined, centroid, matched_refined, matched_centroid):
    """Report nearest points separately from independently assigned distances."""
    rows = []
    labels = {
        (True, True): "shared",
        (True, False): "GLMYgeo_only",
        (False, True): "centroid_only",
        (False, False): "neither",
    }
    for sid in sorted(truth):
        refs = truth[sid]
        calls = len(refined[sid])
        nearest = [
            cdist(refs, points[sid]).min(axis=1) if calls else [None] * len(refs)
            for points in (refined, centroid)
        ]
        for i, (x, y, z) in enumerate(refs):
            first = matched_refined.get((sid, i))
            second = matched_centroid.get((sid, i))
            status = labels[first is not None, second is not None]
            rows.append(
                {
                    "structure": sid,
                    "ion": i + 1,
                    "x_A": x,
                    "y_A": y,
                    "z_A": z,
                    "calls": calls,
                    "status": status,
                    "GLMYgeo_error_A": first,
                    "centroid_error_A": second,
                    "delta_A": first - second if status == "shared" else None,
                    "GLMYgeo_nearest_A": nearest[0][i],
                    "centroid_nearest_A": nearest[1][i],
                }
            )
    return rows


def shared_error_summary(ions):
    """Summarize the same paired ions across readouts, given 1 Å assignment."""
    shared = [row for row in ions if row["status"] == "shared"]
    structures = np.array([row["structure"] for row in shared])
    refined = np.array([row["GLMYgeo_error_A"] for row in shared])
    centroid = np.array([row["centroid_error_A"] for row in shared])
    delta = refined - centroid
    omitted = [
        delta[structures != s].mean() for s in sorted({r["structure"] for r in ions})
    ]
    return dict(
        pairs=len(shared),
        refined_q75_A=np.quantile(refined, 0.75),
        centroid_q75_A=np.quantile(centroid, 0.75),
        refined_q90_A=np.quantile(refined, 0.90),
        centroid_q90_A=np.quantile(centroid, 0.90),
        median_delta_A=np.median(delta),
        refined_above_half=np.sum(refined > 0.50),
        centroid_above_half=np.sum(centroid > 0.50),
        moved_inside_half=np.sum((refined <= 0.50) & (centroid > 0.50)),
        moved_outside_half=np.sum((refined > 0.50) & (centroid <= 0.50)),
        omit_structure_min_A=min(omitted),
        omit_structure_max_A=max(omitted),
    )


def holdout_details(truth, refined, centroid, output):
    """Recompute both one-to-one assignments at each tolerance with fixed calls."""
    references = sum(map(len, truth.values()))
    calls = sum(map(len, refined.values()))
    tolerances = []
    for hundredths in range(25, 201, 5):
        radius = hundredths / 100
        first = match_errors(truth, refined, radius)
        second = match_errors(truth, centroid, radius)
        if radius == 1:
            ions = ion_rows(truth, refined, centroid, first, second)
            write_rows(output / "fixed_ions.csv", ions)
            write_rows(output / "shared_errors.csv", [shared_error_summary(ions)])
        tolerances.append(
            {
                "radius_A": radius,
                "references": references,
                "calls": calls,
                "GLMYgeo_TP": len(first),
                "centroid_TP": len(second),
                "GLMYgeo_F1": 2 * len(first) / (references + calls),
                "centroid_F1": 2 * len(second) / (references + calls),
            }
        )
    write_rows(output / "fixed_tolerances.csv", tolerances)


def evaluate(output=None):
    records, controls = load_candidates()
    with np.load(RESULTS / "candidate_scores.npz", allow_pickle=False) as file:
        scores = dict(file)
    report = json.loads((RESULTS / "zinc_full_report.json").read_text())
    archived = json.loads((RESULTS / "zinc_predictions.json").read_text())
    rows = []
    for name, setting, group, reference, rule, radius in PROTOCOLS:
        weight = report["classifier_mix"]["fixed_second_weight"][name.split("_")[0]]
        params = report["validation"][setting]
        truth, refined, centroid = {}, {}, {}
        for rec in records[group]:
            sid = rec["pid"]
            truth[sid] = rec[reference]
            low, high = scores[sid]
            refined[sid], centroid[sid] = coordinate_pair(
                rec["pts"],
                controls[group, sid][1],
                (1 - weight) * low + weight * high,
                params["cutoff"],
                params["cluster_r"],
            )
            original = np.asarray(archived[name][sid]["xyz"]).reshape(-1, 3)
            np.testing.assert_allclose(refined[sid], original, atol=1e-8, rtol=0)
        rows.append(
            dict(
                protocol=name,
                rule=rule,
                radius_A=radius,
                **compare(truth, refined, centroid, rule, radius),
            )
        )
        if group == "holdout32" and output is not None:
            holdout_details(truth, refined, centroid, output)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "fixed_coordinates.csv", evaluate(args.output))
