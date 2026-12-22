"""Rebuild the three main tables from model scores, coordinates and pose ranks."""

import argparse
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

from docking.paired_docking import CUTOFFS, MODES, first_hits
from rna.matched_statistics import target_metrics

# The zinc scripts import their sibling modules by name.
sys.path.insert(0, str(Path(__file__).resolve().parent / "zinc"))
from evaluate_site_detection import holdout_calls, summarize
from zinc_pipeline import evaluate_m3d_official

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rna():
    models = {"edge_H1": "Edge", "common_H1": "Common witness", "both_H1": "Both"}
    table = pd.DataFrame(index=pd.Index(models.values(), name="Filtration"))
    for edition, n_targets in (("CASP16", 42), ("CASP15", 12)):
        scores = pd.read_csv(RESULTS / "rna" / f"matched_{edition}.csv")
        if scores.target_id.nunique() != n_targets or not scores.structure_id.is_unique:
            raise ValueError(f"Unexpected model pool for {edition}")
        targets = pd.DataFrame(target_metrics(scores, edition, models))
        means = targets.groupby("model")[["rho", "absolute", "first"]].mean().rename(index=models)
        table[f"{edition}_rho"] = means.rho.round(3)
        table[f"{edition}_abs_rho"] = means.absolute.round(3)
        table[f"{edition}_top1_lddt"] = means["first"].round(2)
    return table.reset_index()


def zinc():
    root = RESULTS / "zinc"
    refs = json.loads((root / "site_references.json").read_text())
    probes = json.loads((root / "metal3d_probes.json").read_text())
    fitted = json.loads((root / "zinc_predictions.json").read_text())
    rows = []

    def add(dataset, method, tp, fp, n):
        # Round count ratios once at display precision, including exact half ties.
        def ratio(a, b):
            return (Decimal(a) / Decimal(b)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)

        rows.append([dataset, method, tp, fp, ratio(tp, tp + fp), ratio(tp, n), ratio(2 * tp, tp + fp + n)])

    for dataset, key, truth, radius in (
        ("Metal3D 5 Å", "metal3d_189_5A", refs["tr_all"], 5),
        ("≥3 residues 2 Å", "zincsight_86_2A", refs["tr_3"], 2),
    ):
        methods = {m: probes[m] for m in ("Metal3D 0.75", "Metal3D 0.50")} if radius == 5 else {}
        methods["GLMYgeo"] = {sid: row["xyz"] for sid, row in fitted[key].items()}
        reference = {sid: np.asarray(xyz).reshape(-1, 3) for sid, xyz in truth.items()}
        for method, calls in methods.items():
            if calls.keys() != truth.keys():
                raise ValueError(f"Incomplete site predictions for {method}")
            points = {sid: np.asarray(xyz).reshape(-1, 3) for sid, xyz in calls.items()}
            s = evaluate_m3d_official(points, reference, radius)
            add(dataset, method, s["TP"], s["FP"], s["sites"])

    # One-to-one assignment on the holdout replaces the clustered site rule.
    truth, calls, _ = holdout_calls()
    for method in (
        "BioMetAll", "Metal1D", "Voxel CNN", "PinMyMetal",
        "AllMetal3D", "ZincSight", "Metal3D", "GLMYgeo",
    ):
        s = summarize(truth, calls[method], radius=1.0)
        add("Holdout 1 Å", method, s["matched"], s["false_positives"], s["references"])
    return pd.DataFrame(rows, columns=["Test_set", "Method", "TP", "FP", "Precision", "Recall", "F1"])


def docking():
    root = RESULTS / "docking"
    hits = first_hits(
        pd.read_csv(root / "predictions.csv"), pd.read_parquet(root / "comparison_ranks.parquet")
    )
    methods = {
        "ftdmp": "FTDMP",
        "full": "GLMYgeo (composite)",
        "conventional": "Conventional and physical (direct)",
        "edge": "Edge (direct)",
        "descriptors": "GLMYgeo (direct)",
    }
    labels = [*methods.values(), "Acceptable pose available"]
    table = pd.DataFrame(index=pd.Index(labels, name="Method"))
    for mode in MODES:
        ranks = hits[hits["mode"] == mode].pivot(index="target", columns="method", values="first")
        for k in CUTOFFS:
            counts = ranks[list(methods)].le(k).sum().rename(index=methods)
            counts["Acceptable pose available"] = ranks.ftdmp.le(200).sum()
            table[f"{mode}_top{k}"] = counts
    return table.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    for number, build in enumerate((rna, zinc, docking), start=1):
        table = build()
        name = f"table{number}_{build.__name__}.csv"
        table.to_csv(out / name, index=False)
        print(name, table.to_string(index=False), sep="\n")
