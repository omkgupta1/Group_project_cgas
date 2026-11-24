"""Step 0: Look at the raw Food.com files before cleaning anything.

Prints:
  1. row counts and column types of RAW_recipes.csv and RAW_interactions.csv
  2. whether the `steps` text is really lowercased
  3. the full tag vocabulary with counts (saved to reports/tag_counts.csv)
     so that we can choose the cuisine and course tags by hand

Run:  python scripts/00_inspect_raw.py
"""

import ast
from collections import Counter

import pandas as pd

from cookproc.utils import load_config, project_path

config = load_config()

# ---------------------------------------------------------------- 1. basic info
recipes = pd.read_csv(project_path(config["paths"]["raw_recipes"]))
interactions = pd.read_csv(project_path(config["paths"]["raw_interactions"]))

print("=== RAW_recipes.csv ===")
print("rows:", len(recipes))
print(recipes.dtypes, "\n")

print("=== RAW_interactions.csv ===")
print("rows:", len(interactions))
print(interactions.dtypes, "\n")

print("Rating value counts (0 = review without a rating):")
print(interactions["rating"].value_counts().sort_index(), "\n")

# ---------------------------------------------------------------- 2. is `steps` lowercased?
# `steps` is stored as a string that looks like a Python list, e.g. "['chop onions', 'fry']".
# ast.literal_eval safely turns it into a real list (unlike eval, it cannot run code).
recipes["steps_list"] = recipes["steps"].apply(ast.literal_eval)

all_steps = [step for steps in recipes["steps_list"] for step in steps]
steps_with_upper = sum(1 for step in all_steps if any(ch.isupper() for ch in step))
print(f"Total steps: {len(all_steps)}")
print(f"Steps containing any uppercase letter: {steps_with_upper} "
      f"({100 * steps_with_upper / len(all_steps):.3f}%)\n")

print("Example raw steps from one recipe:")
for step in recipes["steps_list"].iloc[0]:
    print("  -", step)
print()

# ---------------------------------------------------------------- 3. tag vocabulary
recipes["tags_list"] = recipes["tags"].apply(ast.literal_eval)
tag_counts = Counter(tag for tags in recipes["tags_list"] for tag in tags)

tag_table = pd.DataFrame(tag_counts.most_common(), columns=["tag", "n_recipes"])
out_path = project_path("reports/tag_counts.csv")
tag_table.to_csv(out_path, index=False)
print(f"{len(tag_table)} distinct tags. Full list saved to {out_path}")
