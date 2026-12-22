"""Replay the one-angstrom holdout comparison without fitting any model.

Use the archived full-precision GLMYgeo predictions or a regenerated report
directory. Re-select cutoffs for the five methods with scored candidate files
using only the original 44 validation structures.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "zinc"


def match_errors(references_by_id, predicted_by_id, radius=1.0):
    if references_by_id.keys() != predicted_by_id.keys():
        raise ValueError("Prediction and reference structure IDs differ")
    errors = {}
    for sid, coords in references_by_id.items():
        references = np.asarray(coords, dtype=float).reshape(-1, 3)
        predictions = np.asarray(predicted_by_id[sid], dtype=float).reshape(-1, 3)
        if not len(references) or not len(predictions):
            continue
        distances = cdist(references, predictions)
        penalty = (min(distances.shape) + 1) * radius
        i, j = linear_sum_assignment(np.where(distances <= radius, distances, penalty))
        selected = distances[i, j]
        for site, distance in zip(i, selected):
            if distance <= radius:
                errors[sid, int(site)] = float(distance)
    return errors


def summarize(references_by_id, predicted_by_id, radius=1.0):
    errors = list(match_errors(references_by_id, predicted_by_id, radius).values())
    reference_count = sum(map(len, references_by_id.values()))
    prediction_count = sum(map(len, predicted_by_id.values()))
    matched = len(errors)
    return {
        "matched": matched,
        "false_positives": prediction_count - matched,
        "false_negatives": reference_count - matched,
        "predictions": prediction_count,
        "references": reference_count,
        "precision": matched / max(1, prediction_count),
        "recall": matched / max(1, reference_count),
        "f1": 2 * matched / max(1, prediction_count + reference_count),
        "median_error_angstrom": float(np.median(errors)) if errors else None,
        "mean_error_angstrom": float(np.mean(errors)) if errors else None,
    }


def filter_candidates(ids, probes, cutoff):
    return {sid: [row[1:] for row in probes[sid] if row[0] >= cutoff] for sid in ids}


def suppress_nearby(rows):
    """BioMetAll replay: suppress probes within 1 Å of any higher-ranked probe.

    The cutoff selects a prefix of this ordering, so one pass serves every cutoff.
    """
    kept = []
    for row in sorted(rows, reverse=True):
        if not any(sum((a - b) ** 2 for a, b in zip(row[1:], other[1:])) <= 1 for other in kept):
            kept.append(row)
    return kept


def select_cutoff(name, validation, probes):
    if name == "BioMetAll":
        thresholds = np.linspace(0, 1, 101)
    else:
        thresholds = sorted({0.0, *(row[0] for sid in validation for row in probes[sid])})
    # Replay each archived method's tie-breaking rule.
    prefer_precision = name in {"AllMetal3D", "PinMyMetal", "ZincSight"}

    def key(t):
        score = summarize(validation, filter_candidates(validation, probes, t))
        return score["f1"], score["precision"] if prefer_precision else 0, t

    return float(max(thresholds, key=key))


def paired_errors(references, full, comparator):
    """Compare distances only at sites matched independently by both methods."""
    a = match_errors(references, full)
    b = match_errors(references, comparator)
    common = sorted(a.keys() & b.keys())
    if not common:
        return {"common_sites": 0}
    first = np.array([a[key] for key in common])
    second = np.array([b[key] for key in common])
    return {
        "common_sites": len(common),
        "independent_matches": {"GLMYgeo": len(a), "Metal3D": len(b)},
        "median_angstrom": {
            "GLMYgeo": float(np.median(first)),
            "Metal3D": float(np.median(second)),
        },
        "mean_angstrom": {"GLMYgeo": float(first.mean()), "Metal3D": float(second.mean())},
        "mean_difference_angstrom": float((first - second).mean()),
        "median_difference_angstrom": float(np.median(first - second)),
        "GLMYgeo_closer": int(np.sum(first < second)),
        "Metal3D_closer": int(np.sum(second < first)),
    }


def holdout_calls(report_dir=RESULTS):
    """Return the final calls and validation-only selections used for all radii."""
    splits = json.loads((REPO / "data/zinc/zinc_folds.json").read_text())
    test = json.loads((report_dir / "holdout_references.json").read_text())
    predictions = json.loads((report_dir / "zinc_predictions.json").read_text())
    archived = json.loads((RESULTS / "holdout_comparators.json").read_text())
    validation = archived["validation_references"]
    if (
        set(validation) != set(splits["val"])
        or set(test) != set(splits["test"])
        or set(validation).intersection(test)
    ):
        raise ValueError("Holdout or validation IDs do not match the disjoint study splits")
    full = {sid.lower(): row["xyz"] for sid, row in predictions["holdout_32_1A"].items()}
    calls = {"GLMYgeo": full, **archived["retained_test_coordinates"]}
    selections = {}
    for name, probes in archived["scored_candidates"].items():
        if name == "BioMetAll":
            probes = {sid: suppress_nearby(rows) for sid, rows in probes.items()}
        cutoff = select_cutoff(name, validation, probes)
        val = summarize(validation, filter_candidates(validation, probes, cutoff))
        calls[name] = filter_candidates(test, probes, cutoff)
        selections[name] = {"cutoff": cutoff, "validation_f1": val["f1"]}
    return test, calls, selections


def replay(report_dir, paired=False):
    test, calls, selections = holdout_calls(report_dir)
    if paired:
        return paired_errors(test, calls["GLMYgeo"], calls["Metal3D"])
    scores = {name: summarize(test, coords) for name, coords in calls.items()}
    for name, selection in selections.items():
        scores[name].update(selection)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=RESULTS)
    parser.add_argument(
        "--paired", action="store_true", help="GLMYgeo minus Metal3D on shared reference hits"
    )
    args = parser.parse_args()
    print(json.dumps(replay(args.report_dir, args.paired), indent=2))
