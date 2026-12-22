"""Reproduce the oxygen choices and first global fillings at the A38 junction."""

import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cspph.core import VDW_RADII, support_balls
from experiments.separation import path_chain_mechanism as hom

DATA = ROOT / "data/trna_3l0u"


def route(scene, name, nitrogen):
    obj = scene["objects"][name]
    records = [line for line in obj["pdb"].splitlines() if line.startswith(("ATOM", "HETATM"))]
    xyz = {
        (int(s[22:26]), s[12:16].strip()): x
        for s, x in zip(records, obj["coordinates"], strict=True)
    }

    def solve(indices):
        order = sorted(indices)
        centers = np.asarray([xyz[i] for i in order])
        radii = np.asarray([VDW_RADII[i[1][0]] for i in order])
        t, point, certificate = support_balls(centers, radii)
        assert certificate
        return float(t), point

    middle = {(39, "N3"), (38, nitrogen)}
    end = {(38, "N6"), (38, "N1")}
    pairs, joint, positions = [], [], []
    oxygen = ["O2", "O4"]
    for atom in oxygen:
        start = {(38, "N6"), (39, atom)}
        pairs.append([solve(s)[0] for s in (start | middle, start | end, middle | end)])
        t, point = solve(start | middle | end)
        joint.append(t)
        positions.append(point)
    idx = int(np.argmin(joint))
    witness = scene["witnesses"][name + "_witness_" + nitrogen]
    assert np.linalg.norm(positions[idx] - witness) < 2e-6
    return dict(
        oxygen=oxygen[idx],
        pair_scales=pairs,
        joint_scales=joint,
        independent=float(np.min(pairs, axis=0).max()),
        fixed_choice=float(np.max(pairs, axis=1).min()),
        common=joint[idx],
    )


def first_fill(file, prime, remove):
    hom.PRIME = prime
    with np.load(file) as events:
        paths = events["paths"]
        times = events["scales"]
        p, q = map(tuple, events["routes"].tolist())
        birth = float(events["cycle_birth"])
    assert len(times) == len(paths) and np.all(np.diff(times) >= 0)
    cycle = hom.boundary(p)
    for edge, value in hom.boundary(q).items():
        hom.add_term(cycle, edge, -value)
    span = hom.BoundarySpan()
    for scale, path in zip(times, paths.tolist()):
        if not remove or tuple(path) not in (p, q):
            span.insert(hom.boundary(tuple(path)))
        if not span.reduce(cycle):
            return float(max(scale, birth))
    raise ValueError(f"Cycle does not fill in {file.name}")


def main():
    scene = json.loads((DATA / "rna_aligned_scene.json").read_text())
    report = {}
    for name, code in (("crystal", "3L0U"), ("prediction", "3dRNA-3L0U-10")):
        result = {atom: route(scene, name, atom) for atom in ("N1", "N7")}
        report[name] = result
        for row in json.loads((DATA / (code + ".json")).read_text()):
            mode = row["mode"]
            if row["status"] != "filled":
                assert name == "crystal" and mode == "sparse" and not row["mapped_patches"]["108"]
                result[mode] = "missing endpoint"
                continue
            result[mode] = {}
            for k, rule in enumerate(("pairwise", "common")):
                file = DATA / f"{code}_{mode}_{k}.npz"
                values = [
                    first_fill(file, prime, remove)
                    for prime in (2, 1000003)
                    for remove in (False, True)
                ]
                assert np.allclose(values, row[rule]["first_fill"], rtol=0, atol=1e-8)
                result[mode][rule] = values[0]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
