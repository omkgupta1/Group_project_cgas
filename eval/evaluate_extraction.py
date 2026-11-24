"""Evaluate action extraction against the gold annotations (eval/gold_annotations.jsonl).

Metrics (computed over all test recipes together, "micro-averaged"):
  - action precision / recall / F1   multiset match: if gold has STIR twice and we predict it
                                       three times, 2 are correct and 1 is a false positive
  - family F1                        same, after mapping every action to its technique family
  - normalized edit distance         Levenshtein distance between predicted and gold SEQUENCES,
                                       divided by the longer length (0 = identical, 1 = nothing in common);
                                       this is the only metric that checks the ORDER

Compares:  first_word baseline | spacy_dep | spacy_rules (with/without capitalization, with "You" prefix)

Outputs:
  reports/extraction_eval.csv          one row per method
  reports/extraction_per_action.csv    per-action errors of the best method
  reports/extraction_examples.md       10 good and 10 bad examples of the best method

Run:  python eval/evaluate_extraction.py
"""

import json
from collections import Counter

import pandas as pd
from rapidfuzz.distance import Levenshtein

from cookproc.extract_actions import ActionExtractor
from cookproc.utils import load_config, project_path

# (name shown in the table, method, capitalize, prefix_you)
CONFIGS = [
    ("first_word (baseline)", "first_word", True, False),
    ("spacy_dep", "spacy_dep", True, False),
    ("spacy_rules, lowercase", "spacy_rules", False, False),
    ("spacy_rules, 'You' prefix", "spacy_rules", True, True),
    ("spacy_rules (final)", "spacy_rules", True, False),
]


def load_gold(path) -> list[dict]:
    """Read the gold annotations, one JSON object per line."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def multiset_counts(predicted: list[str], gold: list[str]) -> tuple[int, int, int]:
    """Return (true positives, number predicted, number gold) for one recipe, ignoring order."""
    overlap = Counter(predicted) & Counter(gold)        # & keeps the minimum count of each item
    return sum(overlap.values()), len(predicted), len(gold)


def precision_recall_f1(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate(predictions: list[list[str]], golds: list[list[str]], action_to_family: dict) -> dict:
    """All metrics for one method."""
    totals = {"action": [0, 0, 0], "family": [0, 0, 0]}
    distances = []
    for pred, gold in zip(predictions, golds):
        for level, p, g in [("action", pred, gold),
                            ("family", [action_to_family.get(a, "OTHER") for a in pred],
                                       [action_to_family.get(a, "OTHER") for a in gold])]:
            tp, n_pred, n_gold = multiset_counts(p, g)
            totals[level][0] += tp
            totals[level][1] += n_pred
            totals[level][2] += n_gold
        distances.append(Levenshtein.normalized_distance(pred, gold))

    p, r, f = precision_recall_f1(*totals["action"])
    _, _, family_f = precision_recall_f1(*totals["family"])
    return {"precision": p, "recall": r, "f1": f, "family_f1": family_f,
            "edit_distance": sum(distances) / len(distances),
            "exact_match": sum(d == 0 for d in distances) / len(distances)}


def per_action_table(predictions, golds) -> pd.DataFrame:
    """For every action: how often it is in gold, predicted, and correct."""
    rows = {}
    for pred, gold in zip(predictions, golds):
        p_counts, g_counts = Counter(pred), Counter(gold)
        for action in set(p_counts) | set(g_counts):
            row = rows.setdefault(action, {"action": action, "gold": 0, "predicted": 0, "correct": 0})
            row["gold"] += g_counts[action]
            row["predicted"] += p_counts[action]
            row["correct"] += min(p_counts[action], g_counts[action])
    table = pd.DataFrame(rows.values())
    table["missed"] = table["gold"] - table["correct"]
    table["false_positive"] = table["predicted"] - table["correct"]
    table["precision"] = (table["correct"] / table["predicted"]).round(3)
    table["recall"] = (table["correct"] / table["gold"]).round(3)
    return table.sort_values("gold", ascending=False)


def main() -> None:
    config = load_config()
    gold = [g for g in load_gold(project_path("eval/gold_annotations.jsonl")) if g["split"] == "test"]
    recipes = pd.read_parquet(project_path(config["paths"]["recipes_clean"]),
                              columns=["recipe_id", "title", "steps"]).set_index("recipe_id")
    steps = [list(recipes.loc[g["recipe_id"], "steps"]) for g in gold]
    gold_sequences = [g["actions"] for g in gold]
    lexicon_path = project_path(config["paths"]["action_lexicon"])
    print(f"Evaluating on {len(gold)} test recipes ({sum(map(len, gold_sequences))} gold actions)\n")

    rows, final_predictions, action_to_family = [], None, None
    for name, method, capitalize, prefix_you in CONFIGS:
        extractor = ActionExtractor(lexicon_path, method=method, capitalize=capitalize, prefix_you=prefix_you)
        action_to_family = extractor.lexicon["action_to_family"]
        predictions = [[a["action"] for a in recipe] for recipe in extractor.extract_many(steps)]
        rows.append({"method": name, **evaluate(predictions, gold_sequences, action_to_family)})
        final_predictions = predictions          # the last config is the final method

    results = pd.DataFrame(rows).round(3)
    results.to_csv(project_path("reports/extraction_eval.csv"), index=False)
    print(results.to_string(index=False), "\n")

    errors = per_action_table(final_predictions, gold_sequences)
    errors.to_csv(project_path("reports/extraction_per_action.csv"), index=False)
    print("Largest error sources (final method):")
    print(errors.sort_values("missed", ascending=False).head(10).to_string(index=False), "\n")
    print(errors.sort_values("false_positive", ascending=False).head(10).to_string(index=False))

    # ---- 10 best and 10 worst examples (by edit distance) for the report
    scored = sorted(
        ((Levenshtein.normalized_distance(p, g), g_rec, p) for p, g, g_rec in zip(final_predictions, gold_sequences, gold)),
        key=lambda item: item[0])
    lines = ["# Extraction examples (final method, test set)\n",
             "Gold was drafted by Claude (see eval/ANNOTATION_GUIDELINES.md).\n"]
    for title, chosen in [("Good examples (lowest edit distance)", scored[:10]),
                          ("Bad examples (highest edit distance)", scored[-10:])]:
        lines.append(f"\n## {title}\n")
        for dist, g_rec, pred in chosen:
            rid = g_rec["recipe_id"]
            lines.append(f"\n**{recipes.loc[rid, 'title']}** (id {rid}, edit distance {dist:.2f})\n")
            for i, step in enumerate(recipes.loc[rid, "steps"], start=1):
                lines.append(f"{i}. {step}")
            lines.append(f"\n- gold: `{' → '.join(g_rec['actions'])}`")
            lines.append(f"- pred: `{' → '.join(pred)}`\n")
    with open(project_path("reports/extraction_examples.md"), "w") as f:
        f.write("\n".join(lines))
    print("\nSaved reports/extraction_eval.csv, extraction_per_action.csv, extraction_examples.md")


if __name__ == "__main__":
    main()
