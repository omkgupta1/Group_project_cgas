"""One place that loads 'recipes + their action sequences' for the analysis phases (D2-D5)."""

import pandas as pd

from cookproc.extract_actions import load_lexicon
from cookproc.fingerprint import analysis_sequence
from cookproc.utils import load_config, project_path


def load_lexicon_from_config(config: dict | None = None) -> dict:
    config = config or load_config()
    return load_lexicon(project_path(config["paths"]["action_lexicon"]))


def load_analysis_table(sample: bool = False, config: dict | None = None) -> pd.DataFrame:
    """Recipes joined with their extracted actions, ready for analysis.

    Adds the column `seq`: the action sequence with excluded families (SETUP) removed and
    repeated neighbours merged. Recipes with fewer than `analysis.min_actions` actions are dropped.
    `sample=True` uses the outputs of `02_extract_actions.py --sample`.
    """
    config = config or load_config()
    lexicon = load_lexicon_from_config(config)
    suffix = "_sample" if sample else ""

    actions = pd.read_parquet(project_path(config["paths"]["processed_dir"]) / f"actions{suffix}.parquet")
    recipes = pd.read_parquet(project_path(config["paths"]["recipes_clean"]))
    table = recipes.merge(actions, on="recipe_id", how="inner")

    exclude = config["analysis"]["exclude_families"]
    table["seq"] = [analysis_sequence(list(a), lexicon["action_to_family"], exclude) for a in table["actions"]]
    table = table[table["seq"].apply(len) >= config["analysis"]["min_actions"]].reset_index(drop=True)
    return table


def analysis_cuisines(table: pd.DataFrame, config: dict | None = None) -> list[str]:
    """Cuisines with enough recipes for the cross-cuisine analysis (Deliverable 3)."""
    config = config or load_config()
    counts = table["cuisine"].value_counts()
    return sorted(counts[counts >= config["cuisine"]["min_recipes_per_cuisine"]].index)
