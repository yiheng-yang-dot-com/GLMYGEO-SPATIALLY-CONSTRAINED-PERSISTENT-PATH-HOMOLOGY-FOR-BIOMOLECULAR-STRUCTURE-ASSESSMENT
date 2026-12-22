"""Reproduce GLMYgeo from the distributed scores. No model fitting is started."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def run(script, *args, save=None):
    print(f"  {script}", flush=True)
    command = [sys.executable, "-B", script, *map(str, args)]
    if save is None:
        subprocess.run(command, cwd=ROOT, check=True)
    else:
        with save.open("wb") as output:
            subprocess.run(command, cwd=ROOT, stdout=output, check=True)


def check(out):
    run("tests/test_core.py")
    run("tests/check_filtration.py")
    run("tests/check_rankings.py")
    run("tests/check_comparisons.py")


def tables(out):
    run("experiments/main_tables.py", out)


def geometry(out):
    run("experiments/separation/rhombus.py", "--out", out / "rhombus.csv")
    run("experiments/separation/verify_geometric_filtration.py", out / "geometry.json")
    for field in (2, 1000003):
        run(
            "experiments/separation/path_chain_mechanism.py",
            "--field",
            field,
            out / f"cycles_{field}.json",
            "data/patch_graphs",
        )
    two, large = (json.loads((out / f"cycles_{field}.json").read_text()) for field in (2, 1000003))
    if two != large:
        raise ValueError("The two coefficient fields disagree on the eight patch graphs")
    run("experiments/separation/junction.py", save=out / "junction.json")
    run(
        "experiments/separation/contact_sensitivity.py",
        save=out / "contact_sensitivity.json",
    )
    run("figures/measurements.py", "--out", out / "kernel.csv")


def rna(out):
    run("experiments/rna/filtration_sensitivity.py", "--out", out)
    run("experiments/rna/paired_ranking.py", "--out", out)
    run("experiments/rna/matched_statistics.py", "--out", out)
    run("experiments/rna/reference_choices.py", "--out", out)
    run("experiments/rna/sensitivity.py", "--out", out)


def zinc(out):
    run(
        "experiments/zinc/evaluate_site_detection.py",
        "--paired",
        save=out / "site_detection.txt",
    )
    run("experiments/zinc/validation_sensitivity.py", save=out / "validation.txt")
    for script in (
        "holdout_uncertainty",
        "metal3d_comparison",
        "merging_sensitivity",
        "fixed_coordinates",
        "coordinate_examples",
    ):
        run(f"experiments/zinc/{script}.py", "--output", out)


def docking(out):
    run("experiments/docking/budget_sensitivity.py", "--output", out)
    run("experiments/docking/replay_rankings.py")
    run("experiments/docking/paired_docking.py", "--output", out)


def figures(out):
    run("figures/measurements.py")
    subprocess.run(
        ["matlab", "-singleCompThread", "-batch", "run('figures/make_figures.m')"],
        cwd=ROOT,
        check=True,
    )


def main():
    steps = {
        "check": check,
        "tables": tables,
        "geometry": geometry,
        "rna": rna,
        "zinc": zinc,
        "docking": docking,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", nargs="?", choices=[*steps, "all", "figures"], default="check"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "work/replay")
    args = parser.parse_args()
    root = args.out.resolve()
    if args.task == "figures":
        figures(root)
        return
    for name, action in steps.items():
        if args.task in (name, "all"):
            print(name.upper(), flush=True)
            out = root / name
            out.mkdir(exist_ok=True, parents=True)
            action(out)
    print("Replay completed.", flush=True)


if __name__ == "__main__":
    main()
