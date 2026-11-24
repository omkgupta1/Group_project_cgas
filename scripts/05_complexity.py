"""Phase 5 (Deliverable 4): Cooking Process Complexity Index (CPCI) and its analysis.

Outputs
  data/processed/complexity.parquet      per recipe: components, cpci, cpci_pca, cpci_percentile
  data/processed/complexity_params.json  fitted scaling, used by the app to score new recipes
  reports/cpci_components.csv            which components were kept/dropped and why
  reports/cpci_component_correlation.csv
  reports/cpci_pca_loadings.csv
  reports/cpci_correlations.csv          Spearman correlation of CPCI with time, steps, rating, ingredients
  reports/cpci_by_cuisine.csv, cpci_dunn_pvalues.csv, cpci_by_course.csv, cpci_by_diet.csv
  reports/cpci_extremes.csv              5 simplest and 5 most complex recipes per cuisine
  reports/figures/cpci_*.png

Run:  python scripts/05_complexity.py [--sample]
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats

from cookproc.complexity import COMPONENTS, complexity_components, fit_cpci, score_cpci, select_components
from cookproc.data_access import load_analysis_table, load_lexicon_from_config
from cookproc.plotting import CATEGORICAL, SEQUENTIAL_BLUES, save_matplotlib, style_matplotlib
from cookproc.utils import load_config, project_path, set_seed


def diet_group(tags) -> str:
    """vegan > vegetarian > other (only from explicit tags; 'other' means not tagged vegetarian)."""
    tags = set(tags)
    if "vegan" in tags:
        return "vegan"
    if "vegetarian" in tags:
        return "vegetarian"
    return "not tagged vegetarian"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    suffix = "_sample" if args.sample else ""
    out = lambda name: project_path(f"reports/{name}{suffix}.csv")

    config = load_config()
    seed = config["seed"]
    set_seed(seed)
    style_matplotlib()
    lexicon = load_lexicon_from_config(config)
    table = load_analysis_table(sample=args.sample, config=config)

    # ------------------------------------------------------------ 1. components and component selection
    comp = pd.DataFrame([complexity_components(list(s), lexicon["action_to_family"]) for s in table["seq"]])
    corr = comp[COMPONENTS].corr()
    corr.round(3).to_csv(out("cpci_component_correlation"))
    kept, decisions = select_components(comp)
    decisions.to_csv(out("cpci_components"), index=False)
    print("Component selection (drop if |r| > 0.9 with an already kept component):")
    print(decisions.to_string(index=False), "\n")

    # ------------------------------------------------------------ 2. CPCI and PCA check
    params = fit_cpci(comp, kept)
    scores = score_cpci(comp, params)
    result = pd.concat([table[["recipe_id"]], comp, scores], axis=1)
    result["cpci_percentile"] = result["cpci"].rank(pct=True) * 100
    result.to_parquet(project_path(config["paths"]["processed_dir"]) / f"complexity{suffix}.parquet", index=False)
    with open(project_path(config["paths"]["processed_dir"]) / f"complexity_params{suffix}.json", "w") as f:
        json.dump(params, f, indent=1)

    rho_versions = stats.spearmanr(result["cpci"], result["cpci_pca"]).statistic
    loadings = pd.Series(params["pca_loadings"]).rename("loading")
    loadings.to_csv(out("cpci_pca_loadings"))
    print(f"PCA check: PC1 explains {params['pca_explained_variance']:.1%} of the variance; "
          f"Spearman(CPCI, CPCI_pca) = {rho_versions:.3f}")
    print(loadings.round(3).to_string(), "\n")

    # ------------------------------------------------------------ 3. relation to recipe characteristics
    data = table[["recipe_id", "title", "cuisine", "course", "total_minutes", "n_steps", "n_ingredients",
                  "rating_mean", "rating_count", "tags"]].merge(result, on="recipe_id")
    min_ratings = config["ratings"]["min_ratings_for_analysis"]
    rows = []
    for column, subset in [("total_minutes", data), ("n_steps", data), ("n_ingredients", data),
                           (f"rating_mean (>= {min_ratings} ratings)", data[data["rating_count"] >= min_ratings])]:
        name = column.split(" ")[0]
        valid = subset[[name, "cpci"]].dropna()
        r = stats.spearmanr(valid["cpci"], valid[name])
        rows.append({"variable": column, "spearman_rho": r.statistic, "p_value": r.pvalue, "n": len(valid)})
    correlations = pd.DataFrame(rows)
    correlations.to_csv(out("cpci_correlations"), index=False)
    print("Spearman correlation of CPCI with recipe characteristics:")
    print(correlations.round(4).to_string(index=False), "\n")

    # ------------------------------------------------------------ 4. cuisines: Kruskal-Wallis + Dunn
    counts = data["cuisine"].value_counts()
    min_recipes = 20 if args.sample else config["cuisine"]["min_recipes_per_cuisine"]
    cuisines = sorted(counts[counts >= min_recipes].index)
    by_cuisine = data[data["cuisine"].isin(cuisines)]
    groups = [g["cpci"].values for _, g in by_cuisine.groupby("cuisine")]
    kw = stats.kruskal(*groups)
    n, k = len(by_cuisine), len(groups)
    epsilon_sq = (kw.statistic - k + 1) / (n - k)        # effect size of Kruskal-Wallis (0 = none, 1 = all)
    print(f"Kruskal-Wallis across {k} cuisines: H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}, "
          f"epsilon^2 = {epsilon_sq:.3f}")
    dunn = sp.posthoc_dunn(by_cuisine, val_col="cpci", group_col="cuisine", p_adjust="holm")
    dunn.to_csv(out("cpci_dunn_pvalues"))
    n_pairs = k * (k - 1) // 2
    n_sig = int(((dunn.values < 0.05).sum() - 0) / 2)
    print(f"Dunn post-hoc (Holm): {n_sig} of {n_pairs} cuisine pairs differ at p < 0.05\n")

    summary = by_cuisine.groupby("cuisine")["cpci"].describe()[["count", "mean", "25%", "50%", "75%"]]
    summary = summary.sort_values("50%")
    summary.to_csv(out("cpci_by_cuisine"))
    print("CPCI by cuisine (sorted by median):")
    print(summary.round(1).to_string(), "\n")
    pd.Series({"H": kw.statistic, "p_value": kw.pvalue, "epsilon_squared": epsilon_sq, "n": n, "k": k,
               "significant_pairs": n_sig, "total_pairs": n_pairs}).to_csv(out("cpci_kruskal"))

    # ------------------------------------------------------------ 5. course and diet
    course = data.groupby("course")["cpci"].describe()[["count", "mean", "50%"]].sort_values("50%")
    course.to_csv(out("cpci_by_course"))
    data["diet"] = data["tags"].apply(diet_group)
    diet = data.groupby("diet")["cpci"].describe()[["count", "mean", "50%"]]
    diet.to_csv(out("cpci_by_diet"))
    diet_kw = stats.kruskal(*[g["cpci"].values for _, g in data.groupby("diet")])
    print("CPCI by course:\n", course.round(1).to_string(), "\n")
    print("CPCI by diet:\n", diet.round(1).to_string(), f"\nKruskal-Wallis p = {diet_kw.pvalue:.2e}\n")

    # ------------------------------------------------------------ 6. sanity check: extremes per cuisine
    extremes = []
    for cuisine, g in by_cuisine.groupby("cuisine"):
        g = g.sort_values("cpci")
        for kind, part in [("simplest", g.head(5)), ("most complex", g.tail(5))]:
            for _, r in part.iterrows():
                seq = table.loc[table["recipe_id"] == r["recipe_id"], "seq"].iloc[0]
                extremes.append({"cuisine": cuisine, "kind": kind, "recipe_id": r["recipe_id"],
                                 "title": r["title"], "cpci": round(r["cpci"], 1), "sequence": " > ".join(seq)})
    pd.DataFrame(extremes).to_csv(out("cpci_extremes"), index=False)

    # ------------------------------------------------------------ 7. figures
    order = summary.index.tolist()
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.boxplot([by_cuisine.loc[by_cuisine["cuisine"] == c, "cpci"] for c in order], orientation="horizontal",
               tick_labels=order, showfliers=False, widths=0.6, patch_artist=True,
               boxprops={"facecolor": "#c9dcf5", "edgecolor": CATEGORICAL[0]},
               medianprops={"color": CATEGORICAL[0], "linewidth": 2},
               whiskerprops={"color": "#8a8984"}, capprops={"color": "#8a8984"})
    ax.set_xlabel("CPCI (0 = simplest, 100 = most complex)")
    ax.set_title(f"Cooking process complexity by cuisine (Kruskal-Wallis p = {kw.pvalue:.1e}, "
                 f"ε² = {epsilon_sq:.3f})", loc="left")
    ax.grid(axis="y", visible=False)
    save_matplotlib(fig, f"cpci_by_cuisine{suffix}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    valid = data.dropna(subset=["total_minutes"])
    hb = axes[0].hexbin(np.log10(valid["total_minutes"]), valid["cpci"], gridsize=40, mincnt=1,
                        cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", SEQUENTIAL_BLUES[1:]),
                        bins="log")
    axes[0].set_xticks([0, 1, 2, 3], ["1", "10", "100", "1000"])
    axes[0].set_xlabel("Total minutes (log scale)")
    axes[0].set_ylabel("CPCI")
    rho_t = correlations.loc[correlations["variable"] == "total_minutes", "spearman_rho"].iloc[0]
    axes[0].set_title(f"CPCI vs cooking time (Spearman ρ = {rho_t:.2f})", loc="left")
    fig.colorbar(hb, ax=axes[0], label="recipes (log)")
    axes[1].hist(data["cpci"], bins=50, color=CATEGORICAL[0], edgecolor="white", linewidth=0.5)
    axes[1].set_xlabel("CPCI")
    axes[1].set_ylabel("Recipes")
    axes[1].set_title("Distribution of CPCI", loc="left")
    save_matplotlib(fig, f"cpci_time_and_distribution{suffix}")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(corr.values, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", SEQUENTIAL_BLUES),
                      vmin=0, vmax=1)
    ax.set_xticks(range(len(COMPONENTS)), COMPONENTS, rotation=45, ha="right")
    ax.set_yticks(range(len(COMPONENTS)), COMPONENTS)
    for i in range(len(COMPONENTS)):
        for j in range(len(COMPONENTS)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if corr.values[i, j] > 0.6 else "#0b0b0b")
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation between CPCI components", loc="left")
    save_matplotlib(fig, f"cpci_component_correlation{suffix}")
    print("Saved complexity tables and figures.")


if __name__ == "__main__":
    main()
