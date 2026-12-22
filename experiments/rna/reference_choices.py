"""Rebuild the CASP15 C4' labels and vary reference selection at evaluation only."""

import argparse
from itertools import product
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from paired_ranking import read_inputs

ROOT = Path(__file__).resolve().parents[2]
RNA = ROOT / "results" / "rna"
MULTIPLE = {"R1136", "R1138", "R1149"}


def parse(text, *, repair=False):
    import gemmi

    coords = {}
    for chain in gemmi.read_pdb_string(text)[0]:
        name = "A" if repair and chain.name == "0" else chain.name
        for res in chain:
            atoms = [a for a in res if a.name == "C4'"]
            if not atoms:
                continue
            key = (name, res.seqid.num, res.seqid.icode, res.name)
            if key in coords:
                raise ValueError(f"Repeated nucleotide {key}")
            coords[key] = max(atoms, key=lambda a: a.occ).pos.tolist()
    return coords


def score(model, native):
    truth = np.array(list(native.values()))
    xyz = np.array([model.get(k, (np.nan,) * 3) for k in native])
    dist = cdist(truth, truth)
    a, b = np.triu_indices(len(native), k=1)
    near = dist[a, b] < 30
    i, j = a[near], b[near]
    residual = np.abs(np.linalg.norm(xyz[i] - xyz[j], axis=1) - dist[i, j])
    good = np.mean(residual[:, None] < [1, 2, 4, 6], axis=1)
    counts = np.bincount(np.r_[i, j], minlength=len(native))
    total = np.bincount(np.r_[i, j], np.r_[good, good], minlength=len(native))
    return 100 * np.mean(total[counts > 0] / counts[counts > 0])


def rebuild(archive, pool):
    mapping = pd.read_csv(ROOT / "data/rna/CASP15_label_reference_manifest.csv")
    refs = mapping[mapping.status == "include"].groupby("target").reference.agg(list)
    names = set(mapping.reference)
    selected = dict(zip(pool.structure_id, pool.target_id))
    models, natives = {}, {}
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            path = Path(member.name)
            if not member.isfile() or path.suffix != ".pdb":
                continue
            if "CASP15_native" in path.parts and path.stem in names:
                natives[path.stem] = parse(bundle.extractfile(member).read())
            elif "CASP15_decoy" in path.parts and path.stem in selected:
                models[path.stem] = parse(
                    bundle.extractfile(member).read(), repair=selected[path.stem] in MULTIPLE
                )
    if models.keys() != selected.keys() or natives.keys() != names:
        raise ValueError("Incomplete CASP15 source archive")
    rows = []
    for sid, target in selected.items():
        for ref in refs[target]:
            rows.append((sid, target, ref, score(models[sid], natives[ref])))
    return pd.DataFrame(rows, columns=["structure_id", "target_id", "reference", "lddt"])


def sensitivity(table, pool):
    values = table.merge(pool, on=["structure_id", "target_id"], validate="many_to_one")
    options = []
    for target, group in values.groupby("target_id"):
        alternatives = []
        for name, subset in group.groupby("reference"):
            if (
                len(subset) != subset.structure_id.nunique()
                or len(subset) != group.structure_id.nunique()
            ):
                raise ValueError(f"Different model sets for {name}")
            full = abs(spearmanr(subset.lddt, subset.score_corr).statistic)
            potential = abs(spearmanr(subset.lddt, subset.pot_rsRNASP).statistic)
            alternatives.append((target, name, full, potential))
        options.append(alternatives)
    rows = []
    for chosen in product(*options):
        refs = {target: ref for target, ref, *_ in chosen if target in MULTIPLE}
        scores = np.array([x[2:] for x in chosen])
        full, potential = scores.mean(axis=0)
        rows.append(
            dict(
                **refs,
                GLMYgeo=full,
                rsRNASP=potential,
                difference=full - potential,
                targets_won=int((scores[:, 0] > scores[:, 1]).sum()),
            )
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Original CASP15_data.tar.gz for relabeling")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pool = pd.read_csv(RNA / "predictions_CASP15.csv")
    if args.archive:
        table = rebuild(args.archive, pool)
    else:
        table = pd.read_csv(RNA / "reference_quality.csv")
    models, _ = read_inputs(RNA / "inputs/RNA_ranking_inputs.tar.gz")
    pool = pool.merge(
        models[["structure_id", "pot_rsRNASP"]],
        on="structure_id",
        how="left",
        validate="one_to_one",
    )
    check = pool.join(table.groupby("structure_id").lddt.max(), on="structure_id")
    check["error"] = abs(check.lddt - check.label_local_lddt)
    print(check.groupby("target_id").error.max())
    np.testing.assert_allclose(check.lddt, check.label_local_lddt, rtol=0, atol=1e-6)
    args.out.mkdir(parents=True, exist_ok=True)
    variants = sensitivity(table, pool)
    print(variants.select_dtypes("number").agg(["min", "max"]))
    variants.to_csv(args.out / "reference_sensitivity.csv", index=False, float_format="%.12g")
    if args.archive:
        table.to_csv(args.out / "reference_quality.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
