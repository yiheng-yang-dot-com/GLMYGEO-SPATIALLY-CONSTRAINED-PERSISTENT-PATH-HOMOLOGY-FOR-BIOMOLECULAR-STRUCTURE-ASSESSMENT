"""Within-target RNA rankings and finite H1 persistence, without refitting."""

import argparse
import io
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from matched_statistics import grouped_delta
from paired_ranking import family

RESULTS = Path(__file__).resolve().parents[2] / "results"
RNA = RESULTS / "rna"
RANK_METRICS = ("abs_rho", "rho", "tau_b")


def inputs():
    families = pd.read_csv(RNA / "target_ranking.csv").query("method == 'GLMYgeo'")
    with tarfile.open(RNA / "inputs/RNA_ranking_inputs.tar.gz") as bundle:
        raw = bundle.extractfile("rna/rna_physics_all.parquet").read()
        lengths = pd.read_parquet(
            io.BytesIO(raw), columns=["structure_id", "phys_n_nt"]
        )
        rows = (
            bundle.extractfile("rna/c16_vs_c15_hits.tsv").read().decode().splitlines()
        )
    # Match both prediction stages and reference variants of each hit.
    hits = {
        (edition, family(line.split("\t")[col].split("_", 1)[0]))
        for line in rows
        if line.strip()
        for edition, col in (("CASP16", 0), ("CASP15", 2))
    }
    families = families[["edition", "target", "group", "models"]].copy()
    families["cross_hit"] = [
        (edition, family(target)) in hits
        for edition, target in zip(families.edition, families.target)
    ]
    families["group_size"] = families.groupby(["edition", "group"]).target.transform(
        "size"
    )
    data = []
    for edition in ("CASP15", "CASP16"):
        matched = pd.read_csv(RNA / f"matched_{edition}.csv")
        actual = pd.read_csv(RNA / f"predictions_{edition}.csv")
        keys = ["structure_id", "target_id", "label_local_lddt"]
        pd.testing.assert_frame_equal(
            matched[keys].sort_values("structure_id", ignore_index=True),
            actual[keys].sort_values("structure_id", ignore_index=True),
        )
        data.append(matched[keys + ["edge_H1", "common_H1"]].assign(edition=edition))
    models = pd.concat(data).rename(columns={"target_id": "target"})
    features = pd.read_parquet(RESULTS / "filtration/rna.parquet")
    if set(features.structure_id) != set(models.structure_id):
        raise ValueError("Filtration and matched prediction pools differ")
    models = models.merge(features, on="structure_id", validate="one_to_one")
    models = models.merge(lengths, how="left", on="structure_id", validate="one_to_one")
    if not np.isfinite(models.select_dtypes("number")).all().all():
        raise ValueError("Missing or nonfinite RNA ranking or filtration data")
    counts = models.groupby(["edition", "target"]).size()
    if counts.to_dict() != families.set_index(["edition", "target"]).models.to_dict():
        raise ValueError("Candidate counts differ from the target table")
    for field in ("h1_n", "h1_inf"):
        np.testing.assert_array_equal(
            models[f"c2_pw_{field}"], models[f"c2_cw_{field}"]
        )
    models["finite"] = models.c2_pw_h1_n - models.c2_pw_h1_inf
    if (models.finite <= 0).any() or (models.phys_n_nt <= 0).any():
        raise ValueError("Expected positive finite interval and nucleotide counts")
    np.testing.assert_allclose(
        models.c2_dif_totpers, models.c2_cw_h1_totpers - models.c2_pw_h1_totpers
    )
    return families, models


def correlations(x, y):
    if x.nunique() < 2 or y.nunique() < 2:
        raise ValueError("A target has a constant score")
    return spearmanr(x, y).statistic, kendalltau(x, y, variant="b").statistic


def rank_contrast(target):
    scores = {}
    for method in ("edge", "common"):
        rho, tau = correlations(target[method + "_H1"], target.label_local_lddt)
        scores[method + "_abs_rho"] = abs(rho)
        scores[method + "_rho"] = rho
        scores[method + "_tau_b"] = tau
    for metric in RANK_METRICS:
        scores["delta_" + metric] = (
            scores["common_" + metric] - scores["edge_" + metric]
        )
    return scores


def associations(g):
    """Explore the extra finite lifetime and its denominators inside one target."""
    y = g.label_local_lddt
    extra, edge = g.c2_dif_totpers, g.c2_pw_h1_totpers
    variables = {
        "extra": extra,
        "extra_per_nt": extra / g.phys_n_nt,
        "extra_per_finite": extra / g.finite,
        "extra_per_cycle": extra / g.c2_pw_h1_n,
        "extra_over_edge": extra / edge.where(edge > 0),
        "finite_per_nt": g.finite / g.phys_n_nt,
        "edge_per_nt": edge / g.phys_n_nt,
        "common_per_nt": g.c2_cw_h1_totpers / g.phys_n_nt,
    }
    for name, x in variables.items():
        valid = x.notna()
        rho, tau = correlations(x[valid], y[valid])
        yield dict(measure=name, used=int(valid.sum()), rho=rho, tau_b=tau)

    # Assess how much of the rank association remains after accounting for
    # finite interval count, edge persistence, or both within the same target.
    ranks = np.column_stack([y.rank(), extra.rank()])
    controls = {"finite": g.finite.rank(), "edge": edge.rank()}
    for keys in (["finite"], ["edge"], ["finite", "edge"]):
        design = np.column_stack([np.ones(len(y))] + [controls[key] for key in keys])
        beta = np.linalg.lstsq(design, ranks, rcond=None)[0]
        residual = ranks - design @ beta
        rho = np.corrcoef(residual.T)[0, 1]
        yield dict(
            measure="adjust_" + "_".join(keys), used=len(y), rho=rho, tau_b=np.nan
        )


def summarize(values, groups):
    means = values.groupby(groups).mean()
    low, high = grouped_delta(values.to_numpy(), groups.to_numpy())
    group_low, group_high = grouped_delta(means.to_numpy(), means.index.to_numpy())
    return dict(
        mean=values.mean(),
        low=low,
        high=high,
        positive=(values > 0).sum(),
        zero=(values == 0).sum(),
        negative=(values < 0).sum(),
        equal_group_mean=means.mean(),
        equal_group_low=group_low,
        equal_group_high=group_high,
    )


def robustness(targets):
    summaries, omitted = [], []
    for edition, rows in targets.groupby("edition"):
        unique = rows.group_size == 1
        cohorts = {
            "all": rows,
            "no_cross_hits": rows.loc[~rows.cross_hit],
            "singletons": rows.loc[unique],
            "singletons_no_cross_hits": rows.loc[unique & ~rows.cross_hit],
        }
        for cohort, d in cohorts.items():
            for metric in RANK_METRICS:
                delta = d["delta_" + metric]
                info = dict(edition=edition, cohort=cohort, metric=metric)
                # Each omitted group may contain multiple released target IDs.
                out = []
                for group, part in d.groupby("group"):
                    retained = delta.loc[d.group != group]
                    out.append(retained.mean())
                    omitted.append(
                        dict(
                            **info,
                            omitted=group,
                            removed=len(part),
                            targets=len(retained),
                            difference=out[-1],
                        )
                    )
                summaries.append(
                    dict(
                        **info,
                        targets=len(d),
                        groups=d.group.nunique(),
                        models=d.models.sum(),
                        edge=d["edge_" + metric].mean(),
                        common=d["common_" + metric].mean(),
                        **summarize(delta, d.group),
                        omit_min=min(out),
                        omit_max=max(out),
                    )
                )
    return pd.DataFrame(summaries), pd.DataFrame(omitted)


def mechanism_summary(table):
    rows = []
    for (edition, measure), d in table.groupby(["edition", "measure"]):
        for metric in ("rho", "tau_b"):
            if d[metric].isna().all():
                continue
            rows.append(
                dict(
                    edition=edition,
                    measure=measure,
                    metric=metric,
                    targets=len(d),
                    groups=d.group.nunique(),
                    models=d.used.sum(),
                    **summarize(d[metric], d.group),
                )
            )
    return pd.DataFrame(rows)


def analyze(output):
    families, models = inputs()
    differences, geometry = [], []
    for (edition, name), target in models.groupby(["edition", "target"]):
        tag = dict(edition=edition, target=name)
        differences.append(dict(**tag, **rank_contrast(target)))
        geometry.extend(dict(**tag, **row) for row in associations(target))
    keys = ["edition", "target"]
    targets = families.merge(pd.DataFrame(differences), on=keys, validate="one_to_one")
    persistence = families.merge(
        pd.DataFrame(geometry), on=keys, validate="one_to_many"
    )
    summary, omitted = robustness(targets)
    tables = {
        "h1_targets": targets,
        "h1_sensitivity": summary,
        "h1_omit_group": omitted,
        "h1_persistence_targets": persistence,
        "h1_persistence_summary": mechanism_summary(persistence),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / (name + ".csv"), index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    analyze(parser.parse_args().out)
