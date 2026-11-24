"""Phase 6: build the small data folder used by the Streamlit app (app/data/).

The app must stay fast and small enough to deploy, so it only gets:
  - a sample of recipes (up to 600 per analysis cuisine + 15,000 others) with their sequences,
    fingerprints (float16), clusters and complexity scores
  - the result tables produced by phases 2-5
  - pattern support per cuisine (computed on ALL recipes of each cuisine)

Run:  python scripts/06_build_app_data.py
"""

import json
import shutil

import numpy as np
import pandas as pd

from cookproc.data_access import analysis_cuisines, load_analysis_table
from cookproc.patterns import contains_pattern
from cookproc.utils import load_config, project_path, set_seed

PER_CUISINE = 600
OTHER_RECIPES = 15000
N_PATTERNS = 400
TABLES = ["cuisine_top_techniques", "cuisine_characteristic_sequences", "cuisine_family_profile",
          "cuisine_action_usage", "cuisine_js_distance", "patterns_frequent", "archetypes",
          "extraction_eval", "extraction_per_action", "cpci_by_cuisine", "cpci_correlations",
          "cpci_components", "cpci_pca_loadings", "cuisine_classification", "cpci_kruskal", "cpci_by_course",
          "cpci_by_diet", "cluster_k_selection"]
FIGURES = ["cuisine_dendrogram.png", "umap_archetypes.png"]


def main() -> None:
    config = load_config()
    seed = config["seed"]
    set_seed(seed)
    processed = project_path(config["paths"]["processed_dir"])
    app_dir = project_path("app/data")
    app_dir.mkdir(parents=True, exist_ok=True)

    table = load_analysis_table(config=config)
    fp = pd.read_parquet(processed / "fingerprints.parquet")
    X = np.load(processed / "fingerprint_combined.npy")
    complexity = pd.read_parquet(processed / "complexity.parquet")
    assert (fp["recipe_id"].values == table["recipe_id"].values).all()
    cuisines = analysis_cuisines(table, config)

    # ------------------------------------------------------------ recipe sample
    rng = np.random.default_rng(seed)
    chosen = []
    for cuisine in cuisines:
        idx = np.where(table["cuisine"].values == cuisine)[0]
        chosen.extend(rng.choice(idx, size=min(PER_CUISINE, len(idx)), replace=False))
    others = np.setdiff1d(np.arange(len(table)), chosen)
    chosen.extend(rng.choice(others, size=OTHER_RECIPES, replace=False))
    chosen = np.sort(np.array(chosen))

    app = table.iloc[chosen][["recipe_id", "title", "cuisine", "course", "total_minutes", "n_steps",
                              "n_ingredients", "rating_mean", "rating_count", "steps", "seq"]].copy()
    app["cuisine"] = app["cuisine"].where(app["cuisine"].isin(cuisines))     # small cuisines -> None
    app["cluster"] = fp["cluster"].values[chosen]
    app = app.merge(complexity, on="recipe_id", how="left")
    app.to_parquet(app_dir / "recipes_app.parquet", index=False)
    np.save(app_dir / "fingerprints_app.npy", X[chosen].astype(np.float16))
    print(f"App sample: {len(app)} recipes, fingerprints {X[chosen].shape}")

    # ------------------------------------------------------------ complexity reference (for new recipes)
    params = json.load(open(processed / "complexity_params.json"))
    params["cpci_percentiles"] = np.percentile(complexity["cpci"], np.arange(101)).tolist()
    json.dump(params, open(app_dir / "complexity_params.json", "w"))
    shutil.copy(processed / "fingerprint_vocab.json", app_dir / "fingerprint_vocab.json")

    # ------------------------------------------------------------ result tables and figures
    for name in TABLES:
        shutil.copy(project_path(f"reports/{name}.csv"), app_dir / f"{name}.csv")
    for name in FIGURES:
        shutil.copy(project_path(f"reports/figures/{name}"), app_dir / name)
    transitions = pd.read_parquet(processed / "cuisine_transitions.parquet")
    transitions.sort_values("count", ascending=False).groupby("cuisine").head(60).to_parquet(
        app_dir / "cuisine_transitions.parquet", index=False)

    # ------------------------------------------------------------ pattern support per cuisine (all recipes)
    patterns = pd.read_csv(project_path("reports/patterns_frequent.csv"))
    patterns = patterns[patterns["length"] <= 4].head(N_PATTERNS)
    seqs = [list(s) for s in table["seq"]]
    labels = table["cuisine"].where(table["cuisine"].isin(cuisines), "(other)").values
    rows = []
    for pattern in patterns["pattern"]:
        parts = pattern.split(" > ")
        contained = np.fromiter((contains_pattern(s, parts) for s in seqs), dtype=bool, count=len(seqs))
        support = pd.Series(contained).groupby(labels).mean()
        for cuisine, value in support.items():
            rows.append({"pattern": pattern, "cuisine": cuisine, "support": value})
        rows.append({"pattern": pattern, "cuisine": "(all)", "support": contained.mean()})
    support = pd.DataFrame(rows).merge(patterns[["pattern", "length", "informative"]], on="pattern")
    support.to_parquet(app_dir / "pattern_support.parquet", index=False)
    print(f"Pattern support for {len(patterns)} patterns x {len(cuisines) + 2} groups")

    size = sum(f.stat().st_size for f in app_dir.iterdir()) / 1e6
    print(f"app/data written ({size:.1f} MB)")


if __name__ == "__main__":
    main()
