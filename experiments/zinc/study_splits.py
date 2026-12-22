"""Reconstruct the 580/70/59/32 zinc study split from the source rosters."""

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data/zinc"


def verify_study_splits():
    """Apply the archived chain alignment screen and disjoint PDB-ID rule."""
    manifest = json.loads((HERE / "study_splits.json").read_text())
    ion = json.loads((DATA / "zinc_folds.json").read_text())
    pools = {
        "test59": manifest["test59"],
        "holdout32": ion["test"],
        "ion_val": ion["val"],
        "m3d_val": (DATA / "metal3d_assemblies_val.txt").read_text().split(),
        "m3d_train": (DATA / "metal3d_assemblies_train.txt").read_text().split(),
        "ion_train": ion["train"],
    }
    excluded = set()
    hits = (REPO / "results/zinc/mmseqs_hits.tsv").read_text().splitlines()
    for line in hits:
        _, target, identity, qcov, tcov = line.split()
        if float(identity) >= 0.30 and max(float(qcov), float(tcov)) >= 0.50:
            excluded.add(tuple(target.split("__")[:2]))
    expected = json.loads((DATA / "excluded_homologs.json").read_text())
    if excluded != set(map(tuple, expected)):
        raise ValueError("MMseqs2 hits and excluded homologs disagree")

    # Preserve both tests and both validation folds before retaining any training entry.
    seen = set()
    for split, ids in pools.items():
        keep = []
        for pid in sorted(ids):
            if (split, pid) in excluded or pid.lower() in seen:
                continue
            seen.add(pid.lower())
            keep.append(pid)
        if keep != manifest[split]:
            raise ValueError(f"Unexpected structure list for {split}")
    return manifest


def check_cache(records):
    for split, ids in verify_study_splits().items():
        if [row["pid"] for row in records[split]] != ids:
            raise ValueError(f"Regenerate the feature cache for the study splits ({split})")


if __name__ == "__main__":
    for split, ids in verify_study_splits().items():
        print(split, len(ids))
