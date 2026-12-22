"""Replay deposited pose rankings and paired comparisons without model fitting."""

import csv
from collections import Counter, defaultdict
import json
from math import comb
from pathlib import Path
import sys


def records(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def first_success(poses, rank):
    return min(
        (int(float(row[rank])) for row in poses if float(row["label_ligand_rmsd"]) <= 10.0),
        default=201,
    )


def replay(root):
    pools = defaultdict(list)
    data = records(root, "predictions.csv")
    for row in data:
        pools[row["mode"], row["target"]].append(row)
    selections = json.loads((root / "selection_folds.json").read_text())
    expected = {(m, t) for m in ("bound", "unbound") for t in selections}
    if (
        len(selections) != 47
        or set(pools) != expected
        or len({x["structure_id"] for x in data}) != 18800
    ):
        raise ValueError("The deposited target and candidate lists differ")
    curves = records(root, "topk_curves.csv")
    paired = json.loads((root / "paired_comparison.json").read_text())
    ranks = {(r["mode"], r["target"]): r for r in records(root, "first_success_rank.csv")}
    for mode in ("bound", "unbound"):
        cs, ft = [], []
        for target, selection in selections.items():
            key = mode, target
            poses = pools[key]
            for field in ("ftdmp_rank", "final_rank"):
                if sorted(int(float(row[field])) for row in poses) != list(range(1, 201)):
                    raise ValueError(f"Incomplete ranking in {key}/{field}")
            folds = selection["validation_targets"][mode]
            validation = [t for fold in folds for t in fold]
            if (
                len(folds) != 5
                or len(validation) != 46
                or set(validation) != set(selections) - {target}
            ):
                raise ValueError(f"Validation targets differ for {key}")
            obj = selection["radius_objectives"][mode]
            radius = float(min(obj, key=lambda r: (-obj[r], float(r))))
            if {float(p["radius"]) for p in poses} != {radius}:
                raise ValueError(f"Diversity radius differs for {key}")
            cs.append(first_success(poses, "final_rank"))
            ft.append(first_success(poses, "ftdmp_rank"))
            for method, position in (("cspph", cs[-1]), ("ftdmp", ft[-1])):
                value = ranks[key][method + "_first_success_rank"]
                if int(value or 201) != position:
                    raise ValueError(f"First success differs for {key}/{method}")
        if [int(row["k"]) for row in curves] != list(range(1, 21)):
            raise ValueError("Expected consecutive ranks 1 to 20")
        for row in curves:
            k = int(row["k"])
            for method, positions in (("cspph", cs), ("ftdmp", ft)):
                if sum(x <= k for x in positions) != int(row[f"{method}_{mode}"]):
                    raise ValueError(f"Top-{k} count differs for {method}/{mode}")
            if k in (1, 5, 10):
                c = Counter((x <= k, y <= k) for x, y in zip(cs, ft))
                a, b, both = c[True, False], c[False, True], c[True, True]
                p = min(1, sum(comb(a + b, i) for i in range(min(a, b) + 1)) * 2 / 2 ** (a + b))
                if paired[mode][f"pairs_top{k}"] != {
                    "both": both,
                    "cspph_only": a,
                    "ftdmp_only": b,
                    "mcnemar_exact_p": round(p, 4),
                }:
                    raise ValueError(f"Paired comparison differs for {mode} at rank {k}")
                print(f"{mode} Top-{k}: CS-PPH {both + a}/47, FTDMP {both + b}/47, p={p:.4f}")


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[2] / "results/docking"
    replay(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
