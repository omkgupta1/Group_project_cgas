"""Deliverable 2 (part 2): common preparation patterns, process archetypes and process similarity.

  Frequent sequential patterns (PrefixSpan)
      A pattern is an ordered list of actions that appears, in that order, inside a recipe's
      sequence. Gaps are allowed: CHOP -> SIMMER matches CHOP -> FRY -> ADD -> SIMMER.
      Support = share of recipes that contain the pattern. "Closed" patterns are frequent patterns
      with no longer pattern of the same support (removes redundant sub-patterns).

  Process archetypes (k-means clustering of the combined fingerprint)
      k is chosen by the silhouette score over k = k_min..k_max. Each cluster is named after the
      actions that are most over-represented in it compared with all recipes.

  Process similarity
      cosine similarity of combined fingerprints, plus normalized edit distance of the sequences.
"""

import numpy as np
import pandas as pd
from prefixspan import PrefixSpan
from rapidfuzz.distance import Levenshtein
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


# ------------------------------------------------------------------ frequent patterns

def mine_patterns(sequences: list[list[str]], min_support: float, min_length: int, max_length: int,
                  closed: bool = False) -> pd.DataFrame:
    """Frequent (or closed) sequential patterns with PrefixSpan.

    Returns a table: pattern ("A > B > C"), length, n_recipes, support (share of recipes).
    """
    min_count = max(1, int(min_support * len(sequences)))
    miner = PrefixSpan(sequences)
    miner.minlen = min_length
    miner.maxlen = max_length
    found = miner.frequent(min_count, closed=closed)

    table = pd.DataFrame(
        [{"pattern": " > ".join(p), "length": len(p), "n_distinct": len(set(p)), "n_recipes": count}
         for count, p in found])
    if table.empty:
        return table
    table["support"] = table["n_recipes"] / len(sequences)
    # Patterns like ADD > ADD > ADD are frequent but say little; `informative` marks all-distinct patterns.
    table["informative"] = table["n_distinct"] == table["length"]
    return table.sort_values(["support", "length"], ascending=[False, False]).reset_index(drop=True)


def contains_pattern(sequence: list[str], pattern: list[str]) -> bool:
    """True if `pattern` appears in `sequence` in order (gaps allowed)."""
    position = 0
    for action in sequence:
        if action == pattern[position]:
            position += 1
            if position == len(pattern):
                return True
    return False


# ------------------------------------------------------------------ clustering

def choose_k(X: np.ndarray, k_min: int, k_max: int, silhouette_sample: int, seed: int) -> pd.DataFrame:
    """Fit k-means for every k and report the silhouette score (higher = better separated clusters)."""
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X)
        score = silhouette_score(X, model.labels_, sample_size=min(silhouette_sample, len(X)), random_state=seed)
        rows.append({"k": k, "silhouette": score, "inertia": model.inertia_})
    return pd.DataFrame(rows)


def fit_kmeans(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Final k-means; returns the cluster label of every recipe."""
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


def run_hdbscan(points: np.ndarray, kmeans_labels: np.ndarray) -> dict:
    """Density-based clustering (HDBSCAN) as a check on k-means. Label -1 = noise (no cluster).

    It is run on the 2-D UMAP map: in the full 232-dimensional space all points are roughly equally far
    apart, so density-based methods find no clusters there. The adjusted Rand index (ARI) measures how much
    the HDBSCAN clusters agree with k-means (1 = identical, 0 = no better than chance), on non-noise points.
    """
    labels = HDBSCAN(min_cluster_size=max(50, len(points) // 100), copy=True).fit_predict(points)
    clustered = labels != -1
    n_clusters = len(set(labels[clustered]))
    ari = adjusted_rand_score(kmeans_labels[clustered], labels[clustered]) if n_clusters > 1 else float("nan")
    return {"n_clusters": n_clusters, "noise_share": float(np.mean(~clustered)),
            "ari_with_kmeans": float(ari), "n_points": len(points)}


def describe_clusters(labels: np.ndarray, sequences: list[list[str]], titles: list[str], X: np.ndarray,
                      courses: list, n_examples: int = 5) -> pd.DataFrame:
    """Name each cluster ("process archetype") and list its typical actions, bigrams, courses and examples.

    Name = the 3 actions with the highest lift in the cluster (share of cluster recipes that use the action
    divided by the share of all recipes that use it), among actions used by at least 30% of the cluster.
    Examples = the recipes closest to the cluster centre (the most typical members), not random ones.
    """
    all_actions = pd.Series([set(seq) for seq in sequences])
    overall_share = pd.Series([a for s in all_actions for a in s]).value_counts() / len(sequences)
    course_series = pd.Series(courses)

    rows = []
    for cluster in sorted(set(labels)):
        members = np.where(labels == cluster)[0]
        in_cluster = pd.Series([a for i in members for a in all_actions[i]]).value_counts() / len(members)
        common = in_cluster[in_cluster >= 0.30]
        lift = (common / overall_share[common.index]).sort_values(ascending=False)

        bigrams = pd.Series([f"{a}>{b}" for i in members for a, b in zip(sequences[i], sequences[i][1:])])
        mean_length = np.mean([len(sequences[i]) for i in members])
        centre = X[members].mean(axis=0)
        closeness = X[members] @ centre                 # cosine-like: higher = more typical
        examples = members[np.argsort(-closeness)[:n_examples]]
        top_courses = course_series.iloc[members].value_counts(normalize=True).head(3)

        rows.append({
            "cluster": int(cluster),
            "name": " / ".join(lift.index[:3]),
            "n_recipes": len(members),
            "share": len(members) / len(labels),
            "mean_actions": round(float(mean_length), 1),
            "top_actions": ", ".join(f"{a} {s:.0%}" for a, s in in_cluster.head(6).items()),
            "top_bigrams": ", ".join(bigrams.value_counts().head(4).index),
            "top_courses": ", ".join(f"{c} {v:.0%}" for c, v in top_courses.items()),
            "examples": " | ".join(titles[i] for i in examples),
        })
    return pd.DataFrame(rows).sort_values("n_recipes", ascending=False)


# ------------------------------------------------------------------ similarity

def most_similar(query_index: int, X: np.ndarray, sequences: list[list[str]], k: int = 5) -> pd.DataFrame:
    """The k recipes whose process is most similar to recipe number `query_index`.

    X must be L2-normalized (the combined fingerprint is), so the dot product is the cosine similarity.
    """
    cosine = X @ X[query_index]
    cosine[query_index] = -1                       # do not return the recipe itself
    best = np.argpartition(-cosine, k)[:k]
    best = best[np.argsort(-cosine[best])]
    return pd.DataFrame({
        "index": best,
        "cosine": cosine[best],
        "edit_distance": [Levenshtein.normalized_distance(sequences[query_index], sequences[i]) for i in best],
    })
