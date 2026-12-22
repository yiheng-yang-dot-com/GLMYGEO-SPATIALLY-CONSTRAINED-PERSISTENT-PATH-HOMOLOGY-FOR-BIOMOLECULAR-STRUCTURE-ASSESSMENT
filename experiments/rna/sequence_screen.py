"""Remove cross-edition reference hits in the forward CASP16 fit."""

import os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

import rna_ranker as rank
from matched_descriptors import h1_columns


def main():
    data, sims = rank.load_all()
    targets = {
        line.split("\t")[2].split("_")[0].split("v")[0]
        for line in (rank.RUNR / "c16_vs_c15_hits.tsv").read_text().splitlines()
        if line.strip()
    }
    print("Excluding training targets", sorted(targets), flush=True)
    train = data[
        (data.dataset == "CASP15") & ~data.target_id.str.split("v").str[0].isin(targets)
    ].reset_index(drop=True)
    test = data[data.dataset == "CASP16"].reset_index(drop=True)
    print(len(train), train.target_id.unique(), flush=True)
    output = rank.OUT / "sequence_screen"
    output.mkdir(exist_ok=True)
    rank.OUT = output
    columns = {label: h1_columns(data, label) for label in ["pw", "cw"]}
    scores = test[["structure_id", "target_id", "label_local_lddt"]].copy()

    def seed_pair(seed):
        pair = {}
        for name, cols in columns.items():
            global_score, residual, ranking = rank.fit_dual_heads(
                train, test, cols, cols, seeds=(seed,)
            )
            pair[f"{name}_{seed}"] = global_score + 0.8 * residual + 1.8 * ranking
        return pair

    with ThreadPoolExecutor(max_workers=int(os.environ.get("RNA_WORKERS", "1"))) as pool:
        for pair in pool.map(seed_pair, range(5)):
            for name, values in pair.items():
                scores[name] = values
    scores.to_csv(output / "seed_predictions.csv", index=False)
    configs = rank.build_config_cols(data)
    keys = ["CS-PPH (full)", "CS-PPH Single-Model (No Pool Consensus)"]
    training = pd.concat([train, data[data.dataset == "rsRNASP"]], ignore_index=True)
    rank.eval_suite("CASP16", training, test, sims, {key: configs[key] for key in keys})


if __name__ == "__main__":
    main()
