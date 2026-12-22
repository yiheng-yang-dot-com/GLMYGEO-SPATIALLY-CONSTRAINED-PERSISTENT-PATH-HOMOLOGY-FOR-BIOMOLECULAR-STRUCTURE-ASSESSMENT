"""Sensitivity of the molecular feature graph to neighbor limits and record order."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.features.compute_cspph_features import core, parse_atoms


def measure(atoms, k):
    vertices, labels, edges, trunc = core.build_digraph(atoms, knn=k)
    pos = {a.index: a.xyz for a in atoms}
    elem = {a.index: a.element for a in atoms}
    f, _, info = core.compute_features(vertices, labels, edges, pos, elem, atoms)
    stats = dict(
        edges=len(edges),
        removed=trunc["edges_truncated"],
        contacts_removed=trunc["alternatives_truncated"],
        pw=f["c2_pw_h1_totpers"],
        cw=f["c2_cw_h1_totpers"],
        added={k: len(v) for k, v in info["early_fillings"].items()},
    )
    return f, stats


def compare(ref, other):
    cols = sorted(ref.keys() & other.keys())
    a, b = np.array([[f[key] for key in cols] for f in (ref, other)])
    delta = np.abs(a - b) / np.maximum(np.abs(a), 1e-10)
    return dict(
        shared=len(cols),
        different_keys=sorted(ref.keys() ^ other.keys()),
        identical=int((a == b).sum()),
        within_5pct=int((delta < 0.05).sum()),
        median_relative_change=float(np.median(delta)),
    )


def main():
    atoms = parse_atoms(str(ROOT / "data/trna_3l0u/3L0U.pdb"))
    reference, first = measure(atoms, 12)
    result = {"atoms": len(atoms), "default": first}
    shuffled = list(atoms)
    Random(301).shuffle(shuffled)
    renamed = [replace(a, chain="alias_" + a.chain) for a in atoms]
    for name, collection, k in (
        ("k8", atoms, 8),
        ("k16", atoms, 16),
        ("renamed", renamed, 12),
        ("shuffled", shuffled, 12),
    ):
        features, stats = measure(collection, k)
        result[name] = {**stats, **compare(reference, features)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
