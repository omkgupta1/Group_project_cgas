"""Phase 2: run the final action extractor (spacy_rules) on all recipes.

Outputs:
  data/processed/actions.parquet          one row per recipe:
        recipe_id, actions (raw sequence), actions_collapsed (repeats merged), families, n_chunks, n_chunks_with_action
  data/processed/action_details.parquet   one row per extracted action:
        recipe_id, step_idx, chunk_idx, text, action, family, start_char, end_char
  reports/lexicon_coverage_by_cuisine.csv share of chunks with no recognised action, per cuisine
        (checks that non-American cuisines are not under-counted by the lexicon)

Run:  python scripts/02_extract_actions.py            (all recipes, ~10 minutes on 8 cores)
      python scripts/02_extract_actions.py --sample   (config.yaml sample_size recipes)
"""

import argparse
import time

import pandas as pd

from cookproc.extract_actions import ActionExtractor, collapse_repeats
from cookproc.preprocess import prepare_step
from cookproc.utils import load_config, project_path

BATCH_RECIPES = 20000     # recipes per batch, keeps memory use small
N_PROCESS = 8             # parallel spaCy workers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true", help="use config sample_size recipes only")
    args = parser.parse_args()

    config = load_config()
    recipes = pd.read_parquet(project_path(config["paths"]["recipes_clean"]),
                              columns=["recipe_id", "steps", "cuisine"])
    if args.sample:
        recipes = recipes.sample(config["sample_size"], random_state=config["seed"])
    print(f"Extracting actions from {len(recipes)} recipes")

    extractor = ActionExtractor(project_path(config["paths"]["action_lexicon"]), method="spacy_rules")
    all_steps = [list(steps) for steps in recipes["steps"]]
    recipe_ids = recipes["recipe_id"].tolist()

    summary_rows, detail_rows = [], []
    start_time = time.time()
    for start in range(0, len(all_steps), BATCH_RECIPES):
        batch = all_steps[start:start + BATCH_RECIPES]
        batch_results = extractor.extract_many(batch, n_process=N_PROCESS, batch_size=2000)

        for recipe_id, steps, actions in zip(recipe_ids[start:], batch, batch_results):
            sequence = [a["action"] for a in actions]
            n_chunks = sum(len(prepare_step(step)) for step in steps)
            chunks_with_action = len({(a["step_idx"], a["chunk_idx"]) for a in actions})
            summary_rows.append({
                "recipe_id": recipe_id,
                "actions": sequence,
                "actions_collapsed": collapse_repeats(sequence),
                "families": [a["family"] for a in actions],
                "n_chunks": n_chunks,
                "n_chunks_with_action": chunks_with_action,
            })
            for a in actions:
                detail_rows.append({"recipe_id": recipe_id, **a})

        done = min(start + BATCH_RECIPES, len(all_steps))
        print(f"  {done}/{len(all_steps)} recipes  ({time.time() - start_time:.0f} s)")

    summary = pd.DataFrame(summary_rows)
    details = pd.DataFrame(detail_rows)
    out_dir = project_path(config["paths"]["processed_dir"])
    suffix = "_sample" if args.sample else ""
    summary.to_parquet(out_dir / f"actions{suffix}.parquet", index=False)
    details.to_parquet(out_dir / f"action_details{suffix}.parquet", index=False)

    # ---- quick report
    lengths = summary["actions"].apply(len)
    print(f"\nSaved {len(summary)} recipes, {len(details)} actions")
    print(f"Actions per recipe: mean {lengths.mean():.1f}, median {lengths.median():.0f}, "
          f"recipes with 0 actions: {(lengths == 0).sum()}")
    print("Top 20 actions:")
    print(details["action"].value_counts().head(20).to_string())
    print("\nFamily shares:")
    print((details["family"].value_counts(normalize=True) * 100).round(1).to_string())

    # ---- lexicon coverage per cuisine: share of chunks where no action was found
    merged = summary.merge(recipes[["recipe_id", "cuisine"]], on="recipe_id")
    merged["cuisine"] = merged["cuisine"].fillna("(none)")
    coverage = merged.groupby("cuisine")[["n_chunks", "n_chunks_with_action"]].sum()
    coverage["share_chunks_without_action"] = (1 - coverage["n_chunks_with_action"] / coverage["n_chunks"]).round(3)
    coverage = coverage.sort_values("share_chunks_without_action")
    coverage.to_csv(project_path(f"reports/lexicon_coverage_by_cuisine{suffix}.csv"))
    print("\nShare of chunks with no recognised action, per cuisine (lowest and highest):")
    print(coverage["share_chunks_without_action"].head(5).to_string())
    print(coverage["share_chunks_without_action"].tail(5).to_string())


if __name__ == "__main__":
    main()
