"""Small command-line tool to create or review gold action sequences.

For each recipe it shows the steps and a suggested sequence, then you either
  - press Enter        to accept the suggestion
  - type a sequence    e.g.  "CHOP FRY ADD SIMMER"  to replace it
  - type "s"           to skip, or "q" to save and quit

Modes:
  python eval/annotate.py --review     go through the existing gold file (shows the current gold)
                                       and mark each record as checked by a human
  python eval/annotate.py --dev        label the dev recipes (suggestion = extractor output)

Results are written back to eval/gold_annotations.jsonl. Labels should follow
eval/ANNOTATION_GUIDELINES.md and use the names in resources/cooking_actions.yaml.
"""

import argparse
import json

import pandas as pd

from cookproc.extract_actions import ActionExtractor
from cookproc.utils import load_config, project_path

GOLD_PATH = project_path("eval/gold_annotations.jsonl")


def load_records() -> list[dict]:
    if not GOLD_PATH.exists():
        return []
    with open(GOLD_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def save_records(records: list[dict]) -> None:
    with open(GOLD_PATH, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def ask(recipe_title: str, steps: list[str], suggestion: list[str], predicted: list[str]) -> list[str] | str:
    """Show one recipe and return the accepted/corrected sequence, or "s" / "q"."""
    print("\n" + "=" * 80)
    print(recipe_title)
    for i, step in enumerate(steps, start=1):
        print(f"  {i}. {step}")
    print(f"\n  extractor : {' '.join(predicted)}")
    print(f"  suggestion: {' '.join(suggestion)}")
    answer = input("Enter = accept, or type the correct sequence (s = skip, q = quit): ").strip()
    if answer.lower() in ("s", "q"):
        return answer.lower()
    return suggestion if answer == "" else answer.upper().split()


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--review", action="store_true")
    group.add_argument("--dev", action="store_true")
    args = parser.parse_args()

    config = load_config()
    recipes = pd.read_parquet(project_path(config["paths"]["recipes_clean"]),
                              columns=["recipe_id", "title", "steps"]).set_index("recipe_id")
    extractor = ActionExtractor(project_path(config["paths"]["action_lexicon"]))
    records = load_records()

    if args.review:
        todo = [r for r in records if r.get("annotator") != "human"]
    else:
        dev_ids = json.load(open(project_path("eval/gold_sample.json")))["dev"]
        done = {r["recipe_id"] for r in records}
        todo = [{"recipe_id": rid, "actions": None, "split": "dev"} for rid in dev_ids if rid not in done]
    print(f"{len(todo)} recipes to go")

    for record in todo:
        steps = list(recipes.loc[record["recipe_id"], "steps"])
        predicted = extractor.extract_sequence(steps)
        suggestion = record["actions"] if record["actions"] is not None else predicted
        answer = ask(recipes.loc[record["recipe_id"], "title"], steps, suggestion, predicted)
        if answer == "q":
            break
        if answer == "s":
            continue
        record["actions"] = answer
        record["annotator"] = "human"
        if record not in records:
            records.append(record)
        save_records(records)        # save after every recipe so nothing is lost

    print("Saved", GOLD_PATH)


if __name__ == "__main__":
    main()
