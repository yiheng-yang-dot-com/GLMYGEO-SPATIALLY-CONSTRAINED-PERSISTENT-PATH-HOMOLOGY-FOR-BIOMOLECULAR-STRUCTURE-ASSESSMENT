"""Hold a four-edge graph fixed and vary the angle at the intermediate atoms."""

from pathlib import Path
import argparse
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cspph import core

SIDES = ((0, 1), (0, 2), (1, 3), (2, 3))
LENGTH = 3.0
RADIUS = core.VDW_RADII["C"]


def measure(angle):
    half = np.deg2rad(angle / 2)
    x, y = LENGTH * np.sin(half), LENGTH * np.cos(half)
    xyz = np.array([[-x, 0, 0], [0, y, 0], [0, -y, 0], [x, 0, 0]])
    atoms = [
        core.Atom(i, "C", v, "A", i + 1, "ALA", "CA", "prot") for i, v in enumerate(xyz)
    ]
    vertices, labels, full, _ = core.build_digraph(atoms)
    sides = {pair: full[pair] for pair in SIDES}
    pos = dict(enumerate(xyz))
    elem = {i: "C" for i in pos}
    features, _, _ = core.compute_features(vertices, labels, sides, pos, elem, atoms)
    required = LENGTH / (2 * np.cos(half)) if angle <= 90 else x
    expected = max(0, required - RADIUS)
    pw = features["c2_pw_h1_totpers"]
    cw = features["c2_cw_h1_totpers"]
    np.testing.assert_allclose([pw, cw], [0, expected], rtol=0, atol=1e-8)
    # Each route has a separate minimizer, even when the two centers coincide.
    w = max(0.0, (y * y - x * x) / (2 * y))
    for mid, sign in [(1, 1), (2, -1)]:
        s, center, ok = core.support_balls(xyz[[0, mid, 3]], np.full(3, RADIUS))
        assert ok
        np.testing.assert_allclose([s, *center], [cw, 0, sign * w, 0], atol=1e-7)
    return dict(
        angle_deg=angle,
        x_A=x,
        y_A=y,
        witness_offset_A=w,
        radius_A=required,
        edge_A=pw,
        common_A=cw,
        analytic_A=expected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/separation/rhombus.csv"
    )
    output = parser.parse_args().out
    rows = [measure(a) for a in range(60, 121)]
    with output.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Maximum analytic discrepancy",
        max(abs(v["common_A"] - v["analytic_A"]) for v in rows),
    )
