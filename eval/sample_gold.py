"""Draw the recipes used for evaluating action extraction (fixed seed, saved to a file).

  - test set (150 recipes): stratified by cuisine and number of steps.
        For each of the 29 analysis cuisines + "none": 2 short, 2 medium and 1 long recipe
        -> 30 groups x 5 = 150. NEVER used for tuning the rules.
  - dev set (50 recipes): simple random sample from the rest. Used for looking at errors and tuning.

Output: eval/gold_sample.json  {"test": [...recipe_ids], "dev": [...recipe_ids]}

Run:  python eval/sample_gold.py
"""

import json

import pandas as pd

from cookproc.utils import load_config, project_path

STEP_BINS = {"short": (2, 6), "medium": (7, 12), "long": (13, 20)}   # long capped at 20 steps to keep labelling feasible
PER_BIN = {"short": 2, "medium": 2, "long": 1}


def main() -> None:
    config = load_config()
    seed = config["seed"]
    df = pd.read_parquet(project_path(config["paths"]["recipes_clean"]),
                         columns=["recipe_id", "cuisine", "n_steps"])

    # cuisine group: one of the analysis cuisines, or "none"
    counts = df["cuisine"].value_counts()
    big_cuisines = set(counts[counts >= config["cuisine"]["min_recipes_per_cuisine"]].index)
    df["group"] = df["cuisine"].where(df["cuisine"].isin(big_cuisines), "none")

    test_ids = []
    for group in sorted(df["group"].unique()):
        in_group = df[df["group"] == group]
        for bin_name, (low, high) in STEP_BINS.items():
            in_bin = in_group[in_group["n_steps"].between(low, high)]
            test_ids += in_bin.sample(PER_BIN[bin_name], random_state=seed)["recipe_id"].tolist()

    rest = df[~df["recipe_id"].isin(test_ids)]
    dev_ids = rest.sample(50, random_state=seed)["recipe_id"].tolist()

    out = {"test": test_ids, "dev": dev_ids}
    with open(project_path("eval/gold_sample.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"test: {len(test_ids)} recipes, dev: {len(dev_ids)} recipes -> eval/gold_sample.json")


if __name__ == "__main__":
    main()
