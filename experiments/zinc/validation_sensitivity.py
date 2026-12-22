"""Re-select the zinc operating points with and without 2Q4Z in validation."""

import argparse
import json
from pathlib import Path

import numpy as np

import zinc_pipeline as z
from candidate_archive import load_candidates


RESULTS = Path(__file__).resolve().parents[2] / "results/zinc"
THRESHOLDS = np.r_[np.linspace(0.10, 0.90, 41), np.linspace(0.91, 0.99, 17)]


def evaluate(records, scores, label, radius, weight, cutoff, cluster_radius):
    truth, predictions = {}, {}
    for record in records:
        pid = record["pid"]
        truth[pid] = record[label]
        low, high = scores[pid]
        probability = (1 - weight) * low + weight * high
        predictions[pid] = z.consolidate_predictions(
            record["pts"], probability, cutoff, cluster_radius
        )[0]
    return z.evaluate_m3d_official(predictions, truth, radius)


def select(validation, scores, label, radius, weight):
    points = []
    for cluster_radius in (2.5, 3.0):
        for cutoff in THRESHOLDS:
            val = evaluate(validation, scores, label, radius, weight, cutoff, cluster_radius)
            points.append({"cluster_r": cluster_radius, "cutoff": float(cutoff), "val": val})
    # Preserve the report's search order when scores tie.
    best = max(points, key=lambda point: point["val"]["F1"])
    selected = {"max_f1": best}
    if label == "tr_all":
        eligible = [point for point in points if point["val"]["P"] >= 0.935]
        selected["precision_rule"] = max(
            eligible, key=lambda point: point["val"]["F1"], default=best
        )
    return selected


def replay(scores):
    records, _ = load_candidates()
    validation = records["m3d_val"] + records["ion_val"]
    other = [r for r in validation if r["pid"] != "2Q4Z"]
    (excluded,) = [r for r in validation if r["pid"] == "2Q4Z"]
    output = {
        "excluded_id": excluded["pid"],
        "original_validation_count": len(validation),
        "reduced_validation_count": len(other),
        "excluded_candidate_count": len(excluded["pts"]),
        "excluded_reference_counts": {k: len(excluded[k]) for k in ("tr_all", "tr_2", "tr_3")},
        "holdout_validation_count": len(records["ion_val"]),
    }
    for name, label, radius, weight in (
        ("metal3d_189_5A", "tr_all", 5.0, 0.50),
        ("zincsight_86_2A", "tr_3", 2.0, 1.00),
    ):
        low, high = scores[excluded["pid"]]
        max_score = np.max((1 - weight) * low + weight * high) if len(low) else None
        row = {"excluded_max_candidate_score": None if max_score is None else float(max_score)}
        row["original"] = select(validation, scores, label, radius, weight)
        row["without_2Q4Z"] = select(other, scores, label, radius, weight)
        # Test scores are computed only after both operating points have been selected.
        for key in ("original", "without_2Q4Z"):
            for point in row[key].values():
                point["test"] = evaluate(
                    records["test59"],
                    scores,
                    label,
                    radius,
                    weight,
                    point["cutoff"],
                    point["cluster_r"],
                )
        row["selection_changed"] = {
            rule: any(
                row["original"][rule][field] != point[field] for field in ("cluster_r", "cutoff")
            )
            for rule, point in row["without_2Q4Z"].items()
        }
        output[name] = row
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=RESULTS / "candidate_scores.npz")
    args = parser.parse_args()
    with np.load(args.scores, allow_pickle=False) as source:
        result = replay(dict(source))
    print(json.dumps(result, indent=2))
