"""Paired RNA rankings on the deposited candidate pools, with cluster intervals."""

import argparse
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RNA = Path(__file__).resolve().parents[2] / "results" / "rna"
POTENTIALS = {"DFIRE-RNA": "pot_DFIRE", "rsRNASP": "pot_rsRNASP", "cgRNASP": "pot_cgRNASP"}
SCORES = {
    "GLMYgeo": ("score_corr", "score_peak"),
    "Without consensus": ("no_cons_corr", "no_cons_peak"),
    **{name: (key, key) for name, key in POTENTIALS.items()},
}


def family(target):
    return target.split("v", 1)[0][2:]


def read_inputs(archive):
    """Read tables without extracting paths or deserializing Python objects."""
    prefix = "rna/base_tables/model_level_tables/"
    with tarfile.open(archive, "r:gz") as bundle:

        def read(name):
            data = io.BytesIO(bundle.extractfile(name).read())
            return pd.read_csv(data, float_precision="round_trip")

        manifest = read(prefix + "rna_candidate_manifest.csv")
        energies = read("rna/statistical_potentials_casp.csv")
        labels = read("rna/rna_local_lddt_labels_fixed.csv")
        hits = bundle.extractfile("rna/c16_vs_c15_hits.tsv").read().decode().splitlines()

    metadata = pd.read_csv(RNA / "potential_diagnostics.csv")
    for part in (energies, labels, metadata):
        manifest = manifest.merge(part, on="structure_id", validate="one_to_one", how="left")
    if manifest.isna().any().any() or len(manifest) != 8303:
        raise ValueError("Incomplete candidate manifest, energy, label or score diagnostics")
    if set(manifest.score_direction) != {"lower_is_better"}:
        raise ValueError("Unexpected statistical potential score direction")
    # Raw energy is the native scoring rule, without length scaling or blending.
    for key in POTENTIALS.values():
        manifest[key] = -manifest[key]
    return manifest, {family(row.split("\t")[0]) for row in hits if row.strip()}


def predictions(edition, models, results):
    for kind in ("predictions", "no_consensus"):
        data = pd.read_csv(results / f"{kind}_{edition}.csv")
        keys = ["dataset", "target_id", "structure_id"]
        if len(data) != len(models):
            raise ValueError(f"Different candidate count for {edition}/{kind}")
        if kind == "no_consensus":
            data = data.rename(columns={"score_corr": "no_cons_corr", "score_peak": "no_cons_peak"})
        models = models.merge(
            data, on=keys, how="left", validate="one_to_one", suffixes=("", "_saved")
        )
        saved = models.pop("label_local_lddt_saved")
        # The deposited CSVs round labels to eight significant figures.
        np.testing.assert_allclose(saved, models.label_local_lddt, rtol=1e-7, atol=1e-7)
        if kind == "predictions":
            models["label_local_lddt"] = saved
        else:
            np.testing.assert_array_equal(saved, models.label_local_lddt)
    scores = {name for pair in SCORES.values() for name in pair}
    if not np.isfinite(models[sorted(scores)].to_numpy()).all():
        raise ValueError("Missing or nonfinite model scores")
    return models


def groups(edition, hits, results=RNA):
    """Reuse the grouping recorded when this edition served as training data."""
    file = {"CASP15": "selection_CASP16.json", "CASP16": "selection_CASP15.json"}[edition]
    stored = json.loads((results / file).read_text())["target_to_group"]
    names = {
        k.split("__")[1]: v.split("__")[1]
        for k, v in stored.items()
        if k.startswith(edition + "__")
    }
    # These families were excluded from reverse fitting, so no fold was assigned.
    if edition == "CASP16":
        names.update({"R1" + stem: "R1" + stem for stem in hits})
        names.update({"R0" + stem: "R1" + stem for stem in hits})
    return names


def per_target(edition, models, hits, results=RNA):
    names = groups(edition, hits, results)
    rows = []
    for target, pool in models.groupby("target_id"):
        y = pool.label_local_lddt
        for method, (score, peak) in SCORES.items():
            best = pool[peak].max()
            leaders = pool[pool[peak] == best]
            if leaders.label_local_lddt.nunique() != 1:
                raise ValueError(f"Ambiguous best-model quality for {target}/{method}")
            rho = float(spearmanr(pool[score], y).statistic)
            if not np.isfinite(rho):
                raise ValueError(f"Undefined correlation for {target}/{method}")
            rows.append(
                dict(
                    edition=edition,
                    target=target,
                    group=names[target],
                    flagged=edition == "CASP16" and family(target) in hits,
                    models=len(pool),
                    method=method,
                    rho=rho,
                    abs_rho=abs(rho),
                    top1_lddt=leaders.label_local_lddt.iloc[0],
                    leaders=len(leaders),
                )
            )
    return pd.DataFrame(rows)


def compare(frame, cohort):
    """Resample whole groups while keeping each original target equally weighted."""
    counts = frame[frame.method == "GLMYgeo"]
    sizes = counts.groupby("group").size()
    rng = np.random.default_rng(301)
    draws = rng.integers(len(sizes), size=(10000, len(sizes)))
    n_drawn = sizes.to_numpy()[draws].sum(axis=1)
    for metric in ("abs_rho", "top1_lddt"):
        scores = frame.pivot(index=["group", "target"], columns="method", values=metric)
        for method in SCORES:
            if method == "GLMYgeo":
                continue
            delta = scores["GLMYgeo"] - scores[method]
            sums = delta.groupby(level="group").sum().reindex(sizes.index)
            resampled = sums.to_numpy()[draws].sum(axis=1) / n_drawn
            low, high = np.quantile(resampled, [0.025, 0.975])
            omit = (delta.sum() - sums) / (len(delta) - sizes)
            yield dict(
                cohort=cohort,
                comparator=method,
                metric=metric,
                targets=len(counts),
                groups=len(sizes),
                models=counts.models.sum(),
                full=scores["GLMYgeo"].mean(),
                other=scores[method].mean(),
                difference=delta.mean(),
                lower=low,
                upper=high,
                wins=(delta > 0).sum(),
                ties=(delta == 0).sum(),
                losses=(delta < 0).sum(),
                equal_group_difference=(sums / sizes).mean(),
                omit_one_group_min=omit.min(),
                omit_one_group_max=omit.max(),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=RNA / "inputs" / "RNA_ranking_inputs.tar.gz"
    )
    parser.add_argument("--predictions", type=Path, default=RNA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    candidates, hits = read_inputs(args.archive)
    rows, summaries = [], []
    for edition, models in candidates.groupby("dataset"):
        scores = predictions(edition, models, args.predictions)
        table = per_target(edition, scores, hits, args.predictions)
        rows.append(table)
        summaries.extend(compare(table, edition))
        if edition == "CASP16":
            summaries.extend(compare(table[~table.flagged], "CASP16 excluding cross-edition hits"))
    summary = pd.DataFrame(summaries)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "paired_ranking.csv", index=False, float_format="%.9g")
    pd.concat(rows).to_csv(args.out / "target_ranking.csv", index=False, float_format="%.12g")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
