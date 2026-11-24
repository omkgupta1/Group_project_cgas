"""Phase 1: build the clean recipe table data/interim/recipes.parquet.

Run:  python scripts/01_prepare_data.py

Prints a cleaning report, the recipes-per-cuisine table, and 5 random cleaned recipes.
Also saves the cuisine table to reports/cuisine_counts.csv.
"""

import json

import pandas as pd

from cookproc.data_loading import build_clean_recipes
from cookproc.utils import load_config, project_path, set_seed

config = load_config()
set_seed(config["seed"])

df, report = build_clean_recipes(
    recipes_path=project_path(config["paths"]["raw_recipes"]),
    interactions_path=project_path(config["paths"]["raw_interactions"]),
    cuisine_map_path=project_path(config["paths"]["cuisine_map"]),
    min_steps=config["cleaning"]["min_steps"],
    min_minutes=config["cleaning"]["min_minutes"],
    max_minutes=config["cleaning"]["max_minutes"],
)

# ------------------------------------------------------------------ save
out_path = project_path(config["paths"]["recipes_clean"])
df.to_parquet(out_path, index=False)
print(f"Saved {len(df)} recipes to {out_path}\n")

# ------------------------------------------------------------------ cleaning report
print("=== Cleaning report ===")
print(json.dumps(report, indent=2), "\n")

# ------------------------------------------------------------------ cuisine table
min_recipes = config["cuisine"]["min_recipes_per_cuisine"]
cuisine_counts = df["cuisine"].value_counts().rename_axis("cuisine").reset_index(name="n_recipes")
cuisine_counts["used_in_D3"] = cuisine_counts["n_recipes"] >= min_recipes
cuisine_counts.to_csv(project_path("reports/cuisine_counts.csv"), index=False)

print("=== Recipes per cuisine ===")
print(cuisine_counts.to_string(index=False), "\n")
n_none = df["cuisine"].isna().sum()
print(f"No cuisine (none or ambiguous): {n_none} ({100 * n_none / len(df):.1f}%)")
print(f"Cuisines used in D3 (>= {min_recipes} recipes): {cuisine_counts['used_in_D3'].sum()}\n")

# ------------------------------------------------------------------ course table
print("=== Recipes per course ===")
print(df["course"].value_counts(dropna=False).to_string(), "\n")

# ------------------------------------------------------------------ missing values
print("=== Missing values ===")
print(df.isna().sum().to_string(), "\n")

# ------------------------------------------------------------------ 5 random recipes
print("=== 5 random cleaned recipes ===")
for _, row in df.sample(5, random_state=config["seed"]).iterrows():
    print(f"\n[{row.recipe_id}] {row.title}  | cuisine={row.cuisine} | course={row.course} "
          f"| minutes={row.total_minutes} | rating={row.rating_mean} ({row.rating_count})")
    for i, step in enumerate(row.steps, start=1):
        print(f"   {i}. {step}")
