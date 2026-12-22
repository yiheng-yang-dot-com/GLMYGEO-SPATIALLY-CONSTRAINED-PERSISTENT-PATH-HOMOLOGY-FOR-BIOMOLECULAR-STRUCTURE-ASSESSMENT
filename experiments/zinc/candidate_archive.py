"""Read the portable zinc feature archive or re-extract a stratified sample."""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from study_splits import check_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import REPO, WORK  # noqa: E402


def load_candidates():
    path = REPO / "results/zinc/zinc_candidates.npz"
    with np.load(path, allow_pickle=False) as source:
        arrays = dict(source)
    records, controls = {}, {}
    for i, (pid, split) in enumerate(zip(arrays["pid"], arrays["split"])):
        pid, split = str(pid), str(split)
        record = {"pid": pid, "split": split}
        for key in ("pts", "tr_all", "tr_2", "tr_3"):
            begin, end = arrays[key + "_offsets"][i : i + 2]
            record[key] = arrays[key][begin:end]
        begin, end = arrays["pts_offsets"][i : i + 2]
        record["feats"] = arrays["feats"][begin:end]
        record["motifs"] = arrays["motifs"][begin:end].tolist()
        records.setdefault(split, []).append(record)
        controls[split, pid] = (arrays["controls"][begin:end], arrays["centroids"][begin:end])
    check_cache(records)
    return records, controls


def verify_sample(records, controls):
    import zinc_ablations as ablations
    import zinc_pipeline as pipeline

    rows = []
    for split, group in records.items():
        for i in (0, len(group) // 2, len(group) - 1):
            record = group[i]
            pid = record["pid"]
            path = ablations._path_of(split, pid)
            sample = pipeline._worker_featurize((split, pid, path))
            keys = ("pts", "feats", "motifs", "tr_all", "tr_2", "tr_3")
            same = {k: bool(np.array_equal(sample[k], record[k])) for k in keys}
            _, _, fresh, centers = ablations._compute_topo_for_rec((split, pid, sample["pts"]))
            saved, centroids = controls[split, pid]
            same["controls"] = bool(np.array_equal(saved, fresh))
            same["centroids"] = bool(np.array_equal(centroids, centers))
            rows.append(
                {"split": split, "id": pid, "candidates": len(sample["pts"]), "identical": same}
            )
    print(json.dumps(rows, indent=2))
    if not all(all(row["identical"].values()) for row in rows):
        raise ValueError("At least one re-extracted sample differs from the study archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-sample", action="store_true", help="Requires the public structures"
    )
    args = parser.parse_args()
    records, controls = load_candidates()
    if args.verify_sample:
        verify_sample(records, controls)
        return
    folder = WORK / "zinc/data"
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (("featurized_cache", records), ("topo_controls_cache", controls)):
        with (folder / (name + ".pkl")).open("wb") as out:
            pickle.dump(data, out)
    print("Restored candidate features and control descriptors for", len(controls), "structures")


if __name__ == "__main__":
    main()
