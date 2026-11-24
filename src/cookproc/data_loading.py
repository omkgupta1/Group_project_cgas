"""Load the raw Food.com files and turn them into one clean recipe table.

Output schema (one row per recipe):
    recipe_id, title, steps, n_steps, tags, cuisine, course, total_minutes,
    n_ingredients, ingredients, calories, rating_mean, rating_count, submitted
"""

import ast
import unicodedata

import pandas as pd
import yaml


# ------------------------------------------------------------------ small helpers

def parse_list(text: str) -> list:
    """Turn a string like "['chop onions', 'fry']" into a real Python list.

    ast.literal_eval only reads Python literals (lists, strings, numbers),
    so unlike eval() it can never run code hidden in the data.
    Returns an empty list if the text is missing or broken.
    """
    if not isinstance(text, str):
        return []
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []
    return value if isinstance(value, list) else []


def clean_text(text: str) -> str:
    """Normalize unicode (e.g. fancy quotes, non-breaking spaces) and squeeze repeated spaces."""
    text = unicodedata.normalize("NFKC", str(text))
    return " ".join(text.split())


def clean_steps(steps: list) -> list[str]:
    """Clean every step and drop steps that are empty after cleaning."""
    cleaned = [clean_text(step) for step in steps]
    return [step for step in cleaned if step]


# ------------------------------------------------------------------ cuisine and course

def load_cuisine_map(path) -> dict:
    """Read resources/cuisine_map.yaml.

    Returns a dict with:
        tag_to_cuisine: {"cajun": "american", "szechuan": "chinese", ...}
        overrides:      {"tex-mex": ["american", "mexican"], ...}
        course_priority: ["desserts", "beverages", ...]
    """
    with open(path) as f:
        raw = yaml.safe_load(f)

    tag_to_cuisine = {}
    overrides = {}
    for cuisine, info in raw["cuisines"].items():
        for tag in info["tags"]:
            tag_to_cuisine[tag] = cuisine
        overrides[cuisine] = info.get("overrides", [])

    return {
        "tag_to_cuisine": tag_to_cuisine,
        "overrides": overrides,
        "course_priority": raw["course_priority"],
    }


def assign_cuisine(tags: list[str], cuisine_map: dict) -> str | None:
    """Give a recipe one cuisine label, or None if it has none or more than one.

    Steps:
      1. collect every cuisine label that the recipe's tags map to
      2. remove labels that are overridden by a more specific label (e.g. tex-mex removes american)
      3. exactly one label left -> return it, otherwise -> None
    """
    labels = {cuisine_map["tag_to_cuisine"][tag] for tag in tags if tag in cuisine_map["tag_to_cuisine"]}

    overridden = set()
    for label in labels:
        overridden.update(cuisine_map["overrides"][label])
    labels = labels - overridden

    if len(labels) == 1:
        return labels.pop()
    return None


def assign_course(tags: list[str], course_priority: list[str]) -> str | None:
    """Return the first course in the priority list that appears in the recipe's tags."""
    tag_set = set(tags)
    for course in course_priority:
        if course in tag_set:
            return course
    return None


# ------------------------------------------------------------------ ratings

def load_ratings(interactions_path) -> pd.DataFrame:
    """Average rating and number of ratings per recipe.

    A rating of 0 on Food.com means "review written without a star rating",
    so 0s are treated as missing and are not counted.
    """
    interactions = pd.read_csv(interactions_path, usecols=["recipe_id", "rating"])
    rated = interactions[interactions["rating"] > 0]

    ratings = rated.groupby("recipe_id")["rating"].agg(["mean", "count"]).reset_index()
    ratings.columns = ["recipe_id", "rating_mean", "rating_count"]
    return ratings


# ------------------------------------------------------------------ main builder

def build_clean_recipes(recipes_path, interactions_path, cuisine_map_path,
                        min_steps: int, min_minutes: float, max_minutes: float) -> tuple[pd.DataFrame, dict]:
    """Read the raw CSVs, clean them, and return (clean_table, report).

    `report` holds how many rows each cleaning rule removed or changed,
    so the numbers can be shown and quoted in the report.
    """
    report = {}
    raw = pd.read_csv(recipes_path)
    report["raw_recipes"] = len(raw)

    # --- parse the list-like text columns
    df = pd.DataFrame()
    df["recipe_id"] = raw["id"].astype(int)
    df["title"] = raw["name"].fillna("").apply(clean_text)
    df["steps"] = raw["steps"].apply(parse_list).apply(clean_steps)
    df["tags"] = raw["tags"].apply(parse_list)
    df["ingredients"] = raw["ingredients"].apply(parse_list)
    nutrition = raw["nutrition"].apply(parse_list)

    # --- simple columns
    df["n_steps"] = df["steps"].apply(len)          # recount after removing empty steps
    df["n_ingredients"] = raw["n_ingredients"].astype(int)
    df["calories"] = nutrition.apply(lambda values: float(values[0]) if values else None)
    df["submitted"] = pd.to_datetime(raw["submitted"], errors="coerce").dt.date

    # --- cooking time: absurd values become missing (not deleted, the recipe is still useful)
    minutes = raw["minutes"].astype(float)
    bad_time = (minutes < min_minutes) | (minutes > max_minutes)
    report["minutes_set_to_missing_too_small"] = int((minutes < min_minutes).sum())
    report["minutes_set_to_missing_too_large"] = int((minutes > max_minutes).sum())
    df["total_minutes"] = minutes.where(~bad_time)

    # --- drop recipes with too few steps
    too_few = df["n_steps"] < min_steps
    report["dropped_too_few_steps"] = int(too_few.sum())
    df = df[~too_few]

    # --- drop exact duplicates (same title and same steps)
    steps_key = df["steps"].apply(lambda steps: " || ".join(steps))
    duplicated = pd.DataFrame({"title": df["title"], "steps": steps_key}).duplicated()
    report["dropped_duplicates"] = int(duplicated.sum())
    df = df[~duplicated]

    # --- cuisine and course from tags
    cuisine_map = load_cuisine_map(cuisine_map_path)
    df["cuisine"] = df["tags"].apply(lambda tags: assign_cuisine(tags, cuisine_map))
    df["course"] = df["tags"].apply(lambda tags: assign_course(tags, cuisine_map["course_priority"]))

    # --- ratings (left join: recipes without ratings keep rating_mean = NaN, rating_count = 0)
    ratings = load_ratings(interactions_path)
    df = df.merge(ratings, on="recipe_id", how="left")
    df["rating_count"] = df["rating_count"].fillna(0).astype(int)

    column_order = ["recipe_id", "title", "steps", "n_steps", "tags", "cuisine", "course",
                    "total_minutes", "n_ingredients", "ingredients", "calories",
                    "rating_mean", "rating_count", "submitted"]
    df = df[column_order].reset_index(drop=True)
    report["clean_recipes"] = len(df)
    return df, report
