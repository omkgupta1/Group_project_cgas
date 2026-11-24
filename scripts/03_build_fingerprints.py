"""Phase 3 (Deliverable 2): preparation fingerprints, frequent patterns, process archetypes.

Outputs
  data/processed/fingerprints.parquet      per recipe: family shares, family positions, n_actions, cluster
  data/processed/fingerprint_combined.npy  combined fingerprint matrix (rows match fingerprints.parquet)
  data/processed/bag_tfidf.npz, ngrams.npz + fingerprint_vocab.json
  reports/patterns_frequent.csv, reports/patterns_closed.csv
  reports/cluster_k_selection.csv, reports/archetypes.csv, reports/hdbscan_check.json
  reports/figures/umap_archetypes.png (+ .html)

Run:  python scripts/03_build_fingerprints.py [--sample]
"""

import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import umap
from scipy import sparse

from cookproc.data_access import load_analysis_table, load_lexicon_from_config
from cookproc.fingerprint import build_fingerprints, fingerprint_table
from cookproc.patterns import choose_k, describe_clusters, fit_kmeans, mine_patterns, run_hdbscan
from cookproc.plotting import ARCHETYPE_COLORS, save_matplotlib, style_matplotlib
from cookproc.utils import load_config, project_path, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()

    config = load_config()
    seed = config["seed"]
    set_seed(seed)
    lexicon = load_lexicon_from_config(config)
    families = lexicon["families"]
    out_dir = project_path(config["paths"]["processed_dir"])
    suffix = "_sample" if args.sample else ""
    t0 = time.time()

    table = load_analysis_table(sample=args.sample, config=config)
    sequences = [list(s) for s in table["seq"]]
    print(f"{len(table)} recipes with >= {config['analysis']['min_actions']} actions "
          f"(SETUP excluded, repeats merged)")

    # ------------------------------------------------------------ 1. fingerprints
    fp = build_fingerprints(sequences, lexicon["action_to_family"], families)
    print(f"bag of actions: {fp['bag'].shape}, n-grams: {fp['ngrams'].shape}, combined: {fp['combined'].shape}")

    # ------------------------------------------------------------ 2. frequent patterns (on a fixed sample)
    pc = config["patterns"]
    rng = np.random.default_rng(seed)
    pattern_idx = rng.choice(len(sequences), size=min(pc["sample_size"], len(sequences)), replace=False)
    pattern_seqs = [sequences[i] for i in pattern_idx]
    frequent = mine_patterns(pattern_seqs, pc["min_support"], pc["min_length"], pc["max_length"])
    closed = mine_patterns(pattern_seqs, pc["min_support"], pc["min_length"], pc["max_length"], closed=True)
    frequent.to_csv(project_path(f"reports/patterns_frequent{suffix}.csv"), index=False)
    closed.to_csv(project_path(f"reports/patterns_closed{suffix}.csv"), index=False)
    print(f"\n{len(frequent)} frequent and {len(closed)} closed patterns (support >= {pc['min_support']:.0%}, "
          f"mined on {len(pattern_seqs)} recipes)  [{time.time() - t0:.0f} s]")
    print("Top informative patterns (all actions different), length >= 3:")
    print(frequent[frequent["informative"] & (frequent["length"] >= 3)].head(15).to_string(index=False))

    # ------------------------------------------------------------ 3. clustering into process archetypes
    cc = config["clustering"]
    X = fp["combined"]
    k_table = choose_k(X, cc["k_min"], cc["k_max"], cc["silhouette_sample"], seed)
    k_table.to_csv(project_path(f"reports/cluster_k_selection{suffix}.csv"), index=False)
    best_k = int(k_table.loc[k_table["silhouette"].idxmax(), "k"])
    print(f"\nSilhouette by k:\n{k_table.round(4).to_string(index=False)}\nchosen k = {best_k}  "
          f"[{time.time() - t0:.0f} s]")

    labels = fit_kmeans(X, best_k, seed)
    archetypes = describe_clusters(labels, sequences, table["title"].tolist(), X,
                                   table["course"].fillna("(none)").tolist())
    archetypes.to_csv(project_path(f"reports/archetypes{suffix}.csv"), index=False)
    print("\nProcess archetypes:")
    print(archetypes[["cluster", "name", "n_recipes", "mean_actions", "top_courses", "examples"]].to_string(index=False))

    # ------------------------------------------------------------ 4. UMAP picture of the archetypes
    umap_idx = rng.choice(len(X), size=min(cc["umap_sample"], len(X)), replace=False)
    coords = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=seed,
                       compatibility_layout=True).fit_transform(X[umap_idx])
    hdb = run_hdbscan(coords, labels[umap_idx])
    with open(project_path(f"reports/hdbscan_check{suffix}.json"), "w") as f:
        json.dump(hdb, f, indent=1)
    print(f"\nHDBSCAN check on the UMAP map of {hdb['n_points']} recipes: {hdb['n_clusters']} clusters, "
          f"{hdb['noise_share']:.0%} noise, ARI with k-means {hdb['ari_with_kmeans']:.2f}  [{time.time() - t0:.0f} s]")

    names = archetypes.set_index("cluster")["name"]
    plot_df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1],
                            "archetype": [f"{labels[i]}: {names[labels[i]]}" for i in umap_idx],
                            "title": table["title"].iloc[umap_idx].values})
    order = [f"{c}: {names[c]}" for c in archetypes["cluster"]]   # biggest cluster first
    colors = {name: ARCHETYPE_COLORS[i % len(ARCHETYPE_COLORS)] for i, name in enumerate(order)}

    style_matplotlib()
    fig, ax = plt.subplots(figsize=(9, 7))
    for name in order:
        part = plot_df[plot_df["archetype"] == name]
        ax.scatter(part["x"], part["y"], s=3, alpha=0.5, color=colors[name], label=name, linewidths=0)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"Process archetypes (UMAP of {len(umap_idx):,} recipes)", loc="left")
    ax.legend(markerscale=4, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    save_matplotlib(fig, f"umap_archetypes{suffix}")
    px.scatter(plot_df, x="x", y="y", color="archetype", hover_name="title",
               category_orders={"archetype": order}, color_discrete_map=colors, opacity=0.6,
               title="Process archetypes (UMAP)").write_html(
        project_path(f"reports/figures/umap_archetypes{suffix}.html"), include_plotlyjs="cdn")

    # ------------------------------------------------------------ 5. save everything
    fp_table = fingerprint_table(table["recipe_id"].tolist(), fp, families)
    fp_table["n_actions"] = [len(s) for s in sequences]
    fp_table["cluster"] = labels
    fp_table.to_parquet(out_dir / f"fingerprints{suffix}.parquet", index=False)
    np.save(out_dir / f"fingerprint_combined{suffix}.npy", X)
    sparse.save_npz(out_dir / f"bag_tfidf{suffix}.npz", fp["bag"])
    sparse.save_npz(out_dir / f"ngrams{suffix}.npz", fp["ngrams"])
    with open(out_dir / f"fingerprint_vocab{suffix}.json", "w") as f:
        json.dump({"actions": fp["action_names"], "idf": fp["idf"].tolist(),
                   "ngrams": fp["ngram_names"], "families": families}, f)
    print(f"\nSaved fingerprints and figures  [{time.time() - t0:.0f} s total]")


if __name__ == "__main__":
    main()
