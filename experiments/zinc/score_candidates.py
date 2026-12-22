"""Fit the two zinc ensembles once and export per-candidate scores for validation sensitivity."""

import numpy as np

import zinc_pipeline as z
from candidate_archive import load_candidates


def main():
    records, _ = load_candidates()
    train = records["ion_train"] + records["m3d_train"]
    heads = []
    for key, positive, negative in (("tr_2", 1.55, 4.50), ("tr_3", 1.25, 4.00)):
        x, motifs, labels = z.build_training_arrays(train, key, positive, negative)
        heads.append(z.EnsembleScorer(seeds=(0, 1, 2)).fit(x, motifs, labels))
    scores = {}
    for group in ("m3d_val", "ion_val", "test59", "holdout32"):
        for item in records[group]:
            features = item["feats"]
            scores[item["pid"]] = np.vstack(
                [head.predict_proba(features, item["motifs"]) for head in heads]
            )
    target = z.WORK_ZN / "report"
    target.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(target / "candidate_scores.npz", **scores)


if __name__ == "__main__":
    main()
