"""Phase 4 (Deliverable 3): cross-cuisine cooking technique analysis.

Needs the outputs of 02 and 03. Writes result tables to reports/ and figures to reports/figures/:
  cuisine_family_profile.csv        mean family share per cuisine + bootstrap 95% CI
  cuisine_action_usage.csv          share of recipes using each action, per cuisine
  cuisine_logodds.csv               weighted log-odds z-score of every (cuisine, action)
  cuisine_top_techniques.csv        top characteristic techniques per cuisine
  cuisine_characteristic_sequences.csv
  cuisine_js_distance.csv           Jensen-Shannon distance between cuisines (equal-size samples)
  cuisine_classification.csv        process-only cuisine classification vs baseline
  cuisine_classification_top_features.csv, cuisine_confusion_matrix.csv
  data/processed/cuisine_transitions.parquet  (for the app's flow diagrams)

Run:  python scripts/04_cuisine_analysis.py [--sample]
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import confusion_matrix
from matplotlib.colors import LinearSegmentedColormap

from cookproc.cuisine_analysis import (action_counts, action_usage, bigram_distribution, characteristic_sequences,
                                       classify, equal_size_sample, family_profile_by_cuisine,
                                       js_distance_matrix, js_noise_floor, top_coefficients,
                                       weighted_log_odds)
from cookproc.data_access import analysis_cuisines, load_analysis_table, load_lexicon_from_config
from cookproc.plotting import (CATEGORICAL, DIVERGING, FAMILY_COLORS, FAMILY_ORDER, SEQUENTIAL_BLUES,
                               save_matplotlib, style_matplotlib)
from cookproc.utils import load_config, project_path, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    suffix = "_sample" if args.sample else ""

    config = load_config()
    cc = config["cuisine_analysis"]
    seed = config["seed"]
    set_seed(seed)
    style_matplotlib()
    lexicon = load_lexicon_from_config(config)
    families = lexicon["families"]
    out = lambda name: project_path(f"reports/{name}{suffix}.csv")

    # ------------------------------------------------------------ data
    table = load_analysis_table(sample=args.sample, config=config)
    fp = pd.read_parquet(project_path(config["paths"]["processed_dir"]) / f"fingerprints{suffix}.parquet")
    X_all = np.load(project_path(config["paths"]["processed_dir"]) / f"fingerprint_combined{suffix}.npy")
    assert (fp["recipe_id"].values == table["recipe_id"].values).all(), "fingerprints out of date: rerun 03"

    min_recipes = config["cuisine"]["min_recipes_per_cuisine"]
    if args.sample:
        min_recipes = 20                    # the 5,000-recipe sample has few recipes per cuisine
    counts = table["cuisine"].value_counts()
    cuisines = sorted(counts[counts >= min_recipes].index)
    in_d3 = table["cuisine"].isin(cuisines).values
    t = table[in_d3].reset_index(drop=True)
    X = X_all[in_d3]
    profiles = fp.loc[in_d3, [f"share_{f}" for f in families]].values
    seqs = [list(s) for s in t["seq"]]
    labels = t["cuisine"].to_numpy(dtype=str)   # plain numpy strings (pandas 3 uses Arrow strings)
    print(f"{len(cuisines)} cuisines, {len(t)} recipes (cuisines with >= {min_recipes} recipes)")

    # ------------------------------------------------------------ 1. family profile + bootstrap CI
    fam = family_profile_by_cuisine(profiles, labels, cuisines, families, cc["bootstrap"], seed)
    fam.to_csv(out("cuisine_family_profile"), index=False)
    wide = fam.pivot(index="cuisine", columns="family", values="mean_share")[FAMILY_ORDER[:-1]]
    heat_order = wide.sort_values("HEAT_FAT").index
    fig, ax = plt.subplots(figsize=(9, 8))
    left = np.zeros(len(heat_order))
    for family in wide.columns:
        values = wide.loc[heat_order, family].values
        ax.barh(heat_order, values, left=left, color=FAMILY_COLORS[family], label=family,
                edgecolor="white", linewidth=1, height=0.75)
        left += values
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean share of the recipe's actions (SETUP excluded)")
    ax.set_title("Technique-family profile per cuisine (sorted by fat-based heat)", loc="left")
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False)
    ax.grid(axis="y", visible=False)
    save_matplotlib(fig, f"cuisine_family_profile{suffix}")

    # ------------------------------------------------------------ 2. action usage + characteristic techniques
    usage = action_usage(seqs, labels, cuisines)
    usage.to_csv(out("cuisine_action_usage"))
    log_odds = weighted_log_odds(action_counts(seqs, labels, cuisines), cc["logodds_prior_strength"])
    log_odds.to_csv(out("cuisine_logodds"), index=False)
    top = (log_odds.sort_values("z", ascending=False).groupby("cuisine").head(cc["top_k"])
           .sort_values(["cuisine", "z"], ascending=[True, False]))
    top.to_csv(out("cuisine_top_techniques"), index=False)
    print("\nMost characteristic technique per cuisine (log-odds z):")
    best = top.groupby("cuisine").head(3).groupby("cuisine").apply(
        lambda g: ", ".join(f"{a} ({z:.1f})" for a, z in zip(g["action"], g["z"])), include_groups=False)
    print(best.to_string())

    # small multiples for the 9 biggest cuisines
    big = list(counts[cuisines].sort_values(ascending=False).index[:9])
    fig, axes = plt.subplots(3, 3, figsize=(11, 9))
    for ax, cuisine in zip(axes.ravel(), big):
        part = top[top["cuisine"] == cuisine].head(8).iloc[::-1]
        colors = [FAMILY_COLORS[lexicon["action_to_family"][a]] for a in part["action"]]
        ax.barh(part["action"], part["z"], color=colors, height=0.65)
        ax.axvline(1.96, color="#52514e", linestyle="--", linewidth=0.8)
        ax.set_title(f"{cuisine} (n={counts[cuisine]:,})", loc="left", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Characteristic techniques: weighted log-odds z-score vs all other cuisines "
                 "(bar colour = technique family, dashed = 1.96)", x=0.01, ha="left", fontsize=10)
    save_matplotlib(fig, f"cuisine_top_techniques{suffix}")

    # heatmap: how much more/less often each cuisine uses the 30 most common actions (log2 ratio)
    top_actions = usage.mean().sort_values(ascending=False).index[:30]
    overall = pd.Series([a for s in seqs for a in set(s)]).value_counts() / len(seqs)
    lift = np.log2((usage[top_actions] + 1e-3) / (overall[top_actions] + 1e-3))
    order_rows = wide.loc[heat_order].index[::-1]
    fig, ax = plt.subplots(figsize=(12, 8.5))
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    image = ax.imshow(lift.loc[order_rows].values, cmap=cmap, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(top_actions)), top_actions, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(order_rows)), order_rows, fontsize=8)
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.6, label="log2(share of recipes in cuisine / share in all cuisines)")
    ax.set_title("Cuisine x action: over-use (blue) and under-use (orange) of the 30 most common actions",
                 loc="left")
    save_matplotlib(fig, f"cuisine_action_heatmap{suffix}")
    px.imshow(lift.loc[order_rows], color_continuous_scale=DIVERGING, zmin=-2, zmax=2, aspect="auto",
              title="Cuisine x action (log2 usage ratio vs all cuisines)").write_html(
        project_path(f"reports/figures/cuisine_action_heatmap{suffix}.html"), include_plotlyjs="cdn")
    # row-normalized version (each cuisine's action distribution) as a table
    usage[top_actions].div(usage[top_actions].sum(axis=1), axis=0).to_csv(out("cuisine_action_rownorm"))

    # ------------------------------------------------------------ 3. characteristic sequences
    char_seq = characteristic_sequences(seqs, labels, cuisines, cc["seq_min_support_in"], cc["seq_min_recipes"])
    char_seq.to_csv(out("cuisine_characteristic_sequences"), index=False)
    print("\nMost characteristic sequence per cuisine (lift):")
    print(char_seq.groupby("cuisine").head(1)[["cuisine", "sequence", "support_in", "lift"]]
          .round(3).to_string(index=False))

    # ------------------------------------------------------------ 4. transitions + JS distance + dendrogram
    rows = []
    for cuisine in cuisines:
        for (a, b), n in bigram_distribution([s for s, c in zip(seqs, labels) if c == cuisine]).items():
            rows.append({"cuisine": cuisine, "from": a, "to": b, "count": n})
    for (a, b), n in bigram_distribution([list(s) for s in table["seq"]]).items():
        rows.append({"cuisine": "(all recipes)", "from": a, "to": b, "count": n})
    transitions = pd.DataFrame(rows)
    transitions["prob"] = transitions["count"] / transitions.groupby(["cuisine", "from"])["count"].transform("sum")
    transitions.to_parquet(project_path(config["paths"]["processed_dir"]) / f"cuisine_transitions{suffix}.parquet",
                           index=False)

    sample_size = min(cc["equal_sample_size"], int(counts[cuisines].min()))
    jsd = js_distance_matrix(seqs, labels, cuisines, sample_size, cc["seeds"])
    jsd.to_csv(out("cuisine_js_distance"))
    floor = js_noise_floor(seqs, labels, cuisines, sample_size, cc["seeds"])
    floor.to_csv(out("cuisine_js_noise_floor"), index=False)
    between = jsd.values[np.triu_indices(len(cuisines), 1)]
    print(f"\nJS distance between different cuisines: mean {between.mean():.3f} "
          f"(min {between.min():.3f}, max {between.max():.3f}); "
          f"between two samples of the SAME cuisine (noise floor): mean {floor['js_same_cuisine'].mean():.3f} "
          f"over {len(floor)} cuisines")
    tree = linkage(squareform(jsd.values, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(tree, labels=list(jsd.index), leaf_rotation=70, ax=ax, color_threshold=0,
               above_threshold_color=CATEGORICAL[0])
    if len(floor):
        noise = floor["js_same_cuisine"].mean()
        ax.axhline(noise, color="#52514e", linestyle="--", linewidth=1)
        ax.text(ax.get_xlim()[1], noise, f" same-cuisine noise floor ({noise:.2f})", va="center",
                ha="right", fontsize=7, color="#52514e", backgroundcolor="white")
        ax.set_ylim(bottom=0.5)            # zoom in: all distances lie between 0.5 and 0.75
    ax.set_ylabel("Jensen-Shannon distance")
    ax.set_title(f"Cuisines clustered by action-transition distributions "
                 f"({sample_size} recipes per cuisine, {len(cc['seeds'])} seeds)", loc="left")
    ax.grid(axis="x", visible=False)
    save_matplotlib(fig, f"cuisine_dendrogram{suffix}")
    nearest = {c: jsd.loc[c].drop(c).idxmin() for c in cuisines}
    print("\nNearest cuisine by technique (JS distance):", json.dumps(nearest)[:600])

    # ------------------------------------------------------------ 5. classification from process only
    vocab = json.load(open(project_path(config["paths"]["processed_dir"]) / f"fingerprint_vocab{suffix}.json"))
    feature_names = (vocab["actions"] + [f"share_{f}" for f in families]
                     + [f"trans_{a}>{b}" for a in families for b in families])
    results = []

    full = classify(X, labels, seed)
    results.append({"setting": f"all {len(cuisines)} cuisines (class weights)", **_metrics(full)})
    cm = confusion_matrix(labels, full["predicted"], labels=cuisines, normalize="true")
    pd.DataFrame(cm, index=cuisines, columns=cuisines).to_csv(out("cuisine_confusion_matrix"))

    largest = counts[cuisines].idxmax()
    keep = labels != largest
    no_big = classify(X[keep], labels[keep], seed)
    results.append({"setting": f"without {largest}", **_metrics(no_big)})

    equal_runs = []
    for s in cc["seeds"]:
        idx = equal_size_sample(labels, sample_size, s)
        equal_runs.append(_metrics(classify(X[idx], labels[idx], s)))
    equal = pd.DataFrame(equal_runs)
    row = {"setting": f"equal size ({sample_size} per cuisine, {len(cc['seeds'])} seeds)", **equal.mean().to_dict()}
    row["macro_f1_std"] = equal["macro_f1"].std()
    results.append(row)

    results = pd.DataFrame(results)
    results.to_csv(out("cuisine_classification"), index=False)
    print("\nCuisine classification from process fingerprint only:")
    print(results.round(3).to_string(index=False))
    top_coefficients(X, labels, feature_names, k=5).to_csv(out("cuisine_classification_top_features"), index=False)

    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("seq", SEQUENTIAL_BLUES), vmin=0, aspect="auto")
    ax.set_xticks(range(len(cuisines)), cuisines, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(cuisines)), cuisines, fontsize=7)
    ax.set_xlabel("Predicted cuisine")
    ax.set_ylabel("True cuisine")
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.6, label="Share of true cuisine's recipes")
    ax.set_title(f"Confusion matrix, process-only classifier (macro-F1 {full['macro_f1']:.3f})", loc="left")
    save_matplotlib(fig, f"cuisine_confusion_matrix{suffix}")
    print("\nSaved tables and figures.")


def _metrics(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "predicted"}


if __name__ == "__main__":
    main()
