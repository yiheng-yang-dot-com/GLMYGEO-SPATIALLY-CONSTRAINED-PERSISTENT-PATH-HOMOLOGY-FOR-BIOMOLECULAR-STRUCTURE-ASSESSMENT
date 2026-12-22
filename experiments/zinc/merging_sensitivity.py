"""Sensitivity to merging redundant calls, conditional on the existing two classifiers."""

import argparse
import json
from pathlib import Path

import numpy as np

from candidate_archive import load_candidates
from evaluate_site_detection import RESULTS
from holdout_uncertainty import write_rows
from metal3d_comparison import assess, probes
from validation_sensitivity import THRESHOLDS
from zinc_pipeline import consolidate_predictions, evaluate_hungarian_1to1


def candidate_calls(group, scores, radius, exponent, cutoff):
    out = {}
    for record in group:
        sid = record["pid"]
        lo, hi = scores[sid]
        probability = 0.5 * lo + 0.5 * hi
        if (radius, exponent) == (7, 1):
            # Use exactly the point extractor used with the published Metal3D grids.
            out[sid] = np.asarray(probes(record["pts"], probability, cutoff)).reshape(-1, 3)
        else:
            out[sid] = consolidate_predictions(
                record["pts"], probability, cutoff, cluster_radius=radius, power=exponent
            )[0]
    return out


def select(validation, scores, radius, exponent):
    truth = {r["pid"]: r["tr_all"] for r in validation}

    def f1(cutoff):
        calls = candidate_calls(validation, scores, radius, exponent, cutoff)
        return evaluate_hungarian_1to1(calls, truth, 1.0)["F1"]

    return max(THRESHOLDS, key=f1)


def sensitivity():
    records, _ = load_candidates()
    with np.load(RESULTS / "candidate_scores.npz", allow_pickle=False) as bundle:
        scores = dict(bundle)
    validation = records["m3d_val"] + records["ion_val"]
    main = json.loads((RESULTS / "zinc_full_report.json").read_text())["validation"]
    frozen = main["metal3d_5A_precision_ge_0.935"]["cutoff"]
    settings = [(2.5, 2), (7, 2), (7, 1)]
    # Select each cutoff before using the test set. Never select between the merging rules.
    grid = [("original", r, e, frozen) for r, e in settings]
    grid.extend(("validation_1A", r, e, select(validation, scores, r, e)) for r, e in settings)
    test = records["test59"]
    truth = {r["pid"]: r["tr_all"] for r in test}
    samples = np.random.default_rng(0).integers(len(truth), size=(10000, len(truth)))
    rows = []
    for selection, radius, power, cutoff in grid:
        calls = candidate_calls(test, scores, radius, power, cutoff)
        for rule, tolerance in (("site", 5), ("assignment", 5), ("assignment", 1)):
            metrics, _, _ = assess(truth, calls, rule, tolerance, samples)
            rows.append(
                dict(
                    selection=selection,
                    cluster_radius_A=radius,
                    weight_power=power,
                    cutoff=cutoff,
                    predictions=sum(map(len, calls.values())),
                    scoring_rule=rule,
                    tolerance_A=tolerance,
                    **metrics,
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    write_rows(args.output / "merging_sensitivity.csv", sensitivity())
