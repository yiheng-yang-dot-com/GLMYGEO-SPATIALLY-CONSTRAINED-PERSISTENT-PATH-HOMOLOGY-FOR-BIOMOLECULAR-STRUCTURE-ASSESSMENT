"""Paired uncertainty for the 32-protein zinc holdout, conditional on fitted models."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from candidate_archive import load_candidates
from evaluate_site_detection import RESULTS, holdout_calls, match_errors
from validation_sensitivity import THRESHOLDS
from zinc_pipeline import consolidate_predictions, evaluate_hungarian_1to1


def reconstruct_model(test, archived):
    """Repeat validation with the two deposited classifier scores, without refitting."""
    records, _ = load_candidates()
    with np.load(RESULTS / "candidate_scores.npz", allow_pickle=False) as bundle:
        scores = dict(bundle)

    def calls(group, cluster, cutoff):
        predicted = {}
        for entry in records[group]:
            sid = entry["pid"]
            low, high = scores[sid]
            predicted[sid] = consolidate_predictions(
                entry["pts"], (1 - 0.70) * low + 0.70 * high, cutoff, cluster
            )[0]
        return predicted

    val = {entry["pid"]: entry["tr_all"] for entry in records["ion_val"]}
    val_ref = json.loads((RESULTS / "holdout_comparators.json").read_text())[
        "validation_references"
    ]
    for truth, ref in (
        (val, val_ref),
        (test, {r["pid"]: r["tr_all"] for r in records["holdout32"]}),
    ):
        if truth.keys() != ref.keys():
            raise ValueError("Different protein IDs in the coordinate archives")
        for sid, positions in truth.items():
            np.testing.assert_allclose(
                np.reshape(positions, (-1, 3)), np.reshape(ref[sid], (-1, 3)), atol=1e-8, rtol=0
            )

    # Preserve validation grid order and four-place F1 tie handling of zinc_report.py.
    grid = (
        (evaluate_hungarian_1to1(calls("ion_val", r, t), val, 1.0), r, t)
        for r in (2.5, 3.0)
        for t in THRESHOLDS
    )
    best, radius, threshold = max(grid, key=lambda row: row[0]["F1"])
    selected = json.loads((RESULTS / "zinc_full_report.json").read_text())["validation"][
        "holdout_1A_max_f1"
    ]
    if (threshold, radius, best) != (selected["cutoff"], selected["cluster_r"], selected["val"]):
        raise ValueError("GLMYgeo validation selection disagrees with the deposited report")
    regenerated = calls("holdout32", radius, threshold)
    for sid, positions in regenerated.items():
        np.testing.assert_allclose(positions, np.reshape(archived[sid], (-1, 3)), atol=1e-8, rtol=0)
    return {"cutoff": threshold, "validation_f1": best["F1"], "cluster_radius_A": radius}


def performance(truth, predictions, radius, samples):
    """Each bootstrap draw and deletion omits or repeats whole proteins."""
    hits = match_errors(truth, predictions, radius)
    recovered = Counter(sid for sid, _ in hits)
    counts = np.asarray([(recovered[sid], len(predictions[sid]), len(truth[sid])) for sid in truth])
    total = counts.sum(axis=0)
    tp, ncall, ntrue = total

    def f1(x):
        return 2 * x[:, 0] / (x[:, 1] + x[:, 2])

    draws = f1(counts[samples].sum(axis=1))
    deletions = f1(total - counts)
    low, high = np.quantile(draws, [0.025, 0.975])
    row = dict(
        TP=tp,
        FP=ncall - tp,
        FN=ntrue - tp,
        precision=tp / ncall,
        recall=tp / ntrue,
        F1=2 * tp / (ncall + ntrue),
        F1_low=low,
        F1_high=high,
        median_error_A=np.median(list(hits.values())) if hits else None,
    )
    return row, hits, draws, deletions


def shared_error(first, second, proteins, samples):
    """Resample proteins, keeping every jointly recovered site of each draw."""
    common = sorted(first.keys() & second.keys())
    if not common:
        return {"shared_hits": 0}
    paired = np.asarray([(first[key], second[key]) for key in common])
    delta = paired[:, 0] - paired[:, 1]
    index = {sid: i for i, sid in enumerate(proteins)}
    ids = [index[sid] for sid, _ in common]
    sums = np.bincount(ids, weights=delta, minlength=len(proteins))[samples].sum(axis=1)
    counts = np.bincount(ids, minlength=len(proteins))[samples].sum(axis=1)
    valid = counts > 0
    low, high = np.quantile(sums[valid] / counts[valid], [0.025, 0.975])
    return dict(
        shared_hits=len(common),
        GLMYgeo_shared_mean_A=paired[:, 0].mean(),
        comparator_shared_mean_A=paired[:, 1].mean(),
        mean_paired_delta_A=delta.mean(),
        mean_delta_low_A=low,
        mean_delta_high_A=high,
        error_draws=valid.sum(),
    )


def comparison(first, second, proteins, samples):
    a, x, draws, drop = first
    b, y, other_draws, other_drop = second
    low, high = np.quantile(draws - other_draws, [0.025, 0.975])
    delta = drop - other_drop
    keys = sorted(x.keys() & y.keys())
    row = dict(
        delta_F1=a["F1"] - b["F1"],
        delta_low=low,
        delta_high=high,
        delete_min=delta.min(),
        delete_max=delta.max(),
        delete_positive=(delta > 0).sum(),
        delete_tied=(delta == 0).sum(),
        **shared_error(x, y, proteins, samples),
    )
    if keys:
        left, right = np.array([(x[k], y[k]) for k in keys]).T
        row.update(
            GLMYgeo_median_A=np.median(left),
            comparator_median_A=np.median(right),
            median_paired_delta_A=np.median(left - right),
            GLMYgeo_closer=(left < right).sum(),
            comparator_closer=(left > right).sum(),
        )
    return row


def write_rows(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def main(out):
    test, calls, selected = holdout_calls()
    selected["GLMYgeo"] = reconstruct_model(test, calls["GLMYgeo"])
    samples = np.random.default_rng(0).integers(len(test), size=(10000, len(test)))
    summary, paired = [], []
    for radius in (1.0, 0.5, 2.0):
        measured = {k: performance(test, v, radius, samples) for k, v in calls.items()}
        for name, result in measured.items():
            summary.append(
                dict(radius_A=radius, method=name, **selected.get(name, {}), **result[0])
            )
            if name != "GLMYgeo":
                paired.append(
                    dict(
                        radius_A=radius,
                        comparator=name,
                        **comparison(measured["GLMYgeo"], result, test, samples),
                    )
                )
    out.mkdir(exist_ok=True, parents=True)
    write_rows(out / "holdout_recovery.csv", summary)
    write_rows(out / "holdout_paired.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    main(parser.parse_args().output)
