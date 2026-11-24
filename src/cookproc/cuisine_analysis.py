"""Deliverable 3: compare cooking techniques across cuisines.

Methods
  family profile + bootstrap CI   mean share of each technique family per cuisine; 95% confidence interval
                                  from resampling the cuisine's recipes 1,000 times
  weighted log-odds (Monroe et al. 2008, "Fightin' Words")
                                  which actions are used MORE in one cuisine than in all others.
                                  An informative Dirichlet prior (the overall action frequencies) shrinks
                                  rare actions towards zero, so a z-score > 1.96 means "clearly characteristic".
  characteristic sequences        action bigrams/trigrams with enough support inside the cuisine and a high
                                  lift = support inside / support in the other cuisines
  Jensen-Shannon distance         how different two cuisines' action-transition (bigram) distributions are
                                  (0 = identical, 1 = completely different); computed on EQUAL-SIZE random
                                  samples (several seeds) because small samples look more different by chance
  classification                  can the cuisine be predicted from the process fingerprint alone?
                                  logistic regression, stratified 5-fold CV, macro-F1 vs a majority baseline
"""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


# ------------------------------------------------------------------ frequencies

def family_profile_by_cuisine(profiles: np.ndarray, cuisine_labels: np.ndarray, cuisines: list[str],
                              families: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    """Mean family share per cuisine with a bootstrap 95% confidence interval.

    `profiles` is the per-recipe family profile (rows sum to 1), so every recipe counts equally
    no matter how long it is ("per-recipe normalized").
    """
    rng = np.random.default_rng(seed)
    rows = []
    for cuisine in cuisines:
        P = profiles[cuisine_labels == cuisine]
        boot_means = np.array([P[rng.integers(0, len(P), len(P))].mean(axis=0) for _ in range(n_boot)])
        low, high = np.percentile(boot_means, [2.5, 97.5], axis=0)
        for f_idx, family in enumerate(families):
            rows.append({"cuisine": cuisine, "family": family, "mean_share": P[:, f_idx].mean(),
                         "ci_low": low[f_idx], "ci_high": high[f_idx], "n_recipes": len(P)})
    return pd.DataFrame(rows)


def action_counts(sequences: list[list[str]], cuisine_labels, cuisines: list[str]) -> pd.DataFrame:
    """Table cuisine x action with the number of times each action occurs."""
    counts = {c: Counter() for c in cuisines}
    for seq, cuisine in zip(sequences, cuisine_labels):
        if cuisine in counts:
            counts[cuisine].update(seq)
    return pd.DataFrame(counts).T.fillna(0).astype(int)


def action_usage(sequences: list[list[str]], cuisine_labels, cuisines: list[str]) -> pd.DataFrame:
    """Table cuisine x action with the SHARE OF RECIPES that use each action at least once."""
    used = action_counts([list(set(s)) for s in sequences], cuisine_labels, cuisines)
    n_recipes = pd.Series(cuisine_labels).value_counts()
    return used.div(n_recipes[used.index], axis=0)


# ------------------------------------------------------------------ characteristic techniques

def weighted_log_odds(counts: pd.DataFrame, prior_strength: float) -> pd.DataFrame:
    """Weighted log-odds ratio with an informative Dirichlet prior: each cuisine vs all the others.

    For cuisine i, action w (y = counts, n = total counts, a = prior pseudo-counts):
        a_w   = prior_strength * (share of action w in all cuisines together)
        delta = log((y_iw + a_w) / (n_i + a0 - y_iw - a_w)) - log((y_jw + a_w) / (n_j + a0 - y_jw - a_w))
        z     = delta / sqrt(1 / (y_iw + a_w) + 1 / (y_jw + a_w))
    where j = all other cuisines. Positive z = used more in cuisine i.
    """
    total = counts.sum(axis=0)
    alpha = prior_strength * total / total.sum()
    alpha0 = alpha.sum()
    rows = []
    for cuisine in counts.index:
        y_i = counts.loc[cuisine]
        y_j = total - y_i
        n_i, n_j = y_i.sum(), y_j.sum()
        log_odds_i = np.log((y_i + alpha) / (n_i + alpha0 - y_i - alpha))
        log_odds_j = np.log((y_j + alpha) / (n_j + alpha0 - y_j - alpha))
        delta = log_odds_i - log_odds_j
        z = delta / np.sqrt(1 / (y_i + alpha) + 1 / (y_j + alpha))
        rows.append(pd.DataFrame({"cuisine": cuisine, "action": counts.columns, "count": y_i.values,
                                  "delta": delta.values, "z": z.values}))
    return pd.concat(rows, ignore_index=True)


def ngram_set(sequence: list[str], n_min: int = 2, n_max: int = 3) -> set[str]:
    """All contiguous n-grams of a sequence, as 'A > B' strings."""
    grams = set()
    for n in range(n_min, n_max + 1):
        for i in range(len(sequence) - n + 1):
            grams.add(" > ".join(sequence[i:i + n]))
    return grams


def characteristic_sequences(sequences: list[list[str]], cuisine_labels, cuisines: list[str],
                             min_support_in: float, min_recipes: int) -> pd.DataFrame:
    """Action bigrams/trigrams that are common in a cuisine and rare in the other cuisines.

    support_in  = share of the cuisine's recipes that contain the n-gram
    support_out = share of the other analysis cuisines' recipes that contain it
    lift        = support_in / support_out   (2 = twice as common in this cuisine)
    """
    labels = np.asarray(cuisine_labels)
    grams_per_recipe = [ngram_set(s) for s in sequences]
    n_per_cuisine = pd.Series(labels).value_counts()
    counts = {c: Counter() for c in cuisines}
    for grams, cuisine in zip(grams_per_recipe, labels):
        if cuisine in counts:
            counts[cuisine].update(grams)
    table = pd.DataFrame(counts).fillna(0)                 # n-gram x cuisine
    n_total = sum(n_per_cuisine[c] for c in cuisines)

    rows = []
    for cuisine in cuisines:
        inside = table[cuisine]
        outside = table.drop(columns=cuisine).sum(axis=1)
        support_in = inside / n_per_cuisine[cuisine]
        support_out = (outside + 1) / (n_total - n_per_cuisine[cuisine] + 1)   # +1 avoids division by zero
        keep = (support_in >= min_support_in) & (inside >= min_recipes)
        part = pd.DataFrame({"cuisine": cuisine, "sequence": table.index[keep],
                             "n_recipes": inside[keep].astype(int).values,
                             "support_in": support_in[keep].values, "support_out": support_out[keep].values})
        part["lift"] = part["support_in"] / part["support_out"]
        rows.append(part)
    return pd.concat(rows, ignore_index=True).sort_values(["cuisine", "lift"], ascending=[True, False])


# ------------------------------------------------------------------ similarity between cuisines

def bigram_distribution(sequences: list[list[str]]) -> Counter:
    """Counts of action transitions (A -> B) over a set of recipes = the cuisine's transition matrix."""
    counts = Counter()
    for seq in sequences:
        counts.update(zip(seq, seq[1:]))
    return counts


def js_distance_matrix(sequences: list[list[str]], cuisine_labels, cuisines: list[str],
                       sample_size: int, seeds: list[int]) -> pd.DataFrame:
    """Average Jensen-Shannon distance between cuisines' transition distributions, on equal-size samples."""
    labels = np.asarray(cuisine_labels)
    index_by_cuisine = {c: np.where(labels == c)[0] for c in cuisines}
    total = np.zeros((len(cuisines), len(cuisines)))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        dists = {}
        for c in cuisines:
            chosen = rng.choice(index_by_cuisine[c], size=sample_size, replace=False)
            dists[c] = bigram_distribution([sequences[i] for i in chosen])
        keys = sorted(set().union(*dists.values()))
        vectors = {c: np.array([dists[c][k] for k in keys], dtype=float) for c in cuisines}
        for a, ca in enumerate(cuisines):
            for b, cb in enumerate(cuisines):
                if a < b:
                    d = jensenshannon(vectors[ca], vectors[cb], base=2)
                    total[a, b] += d
                    total[b, a] += d
    return pd.DataFrame(total / len(seeds), index=cuisines, columns=cuisines)


def js_noise_floor(sequences: list[list[str]], cuisine_labels, cuisines: list[str],
                   sample_size: int, seeds: list[int]) -> pd.DataFrame:
    """JS distance between two DISJOINT random samples of the SAME cuisine.

    This is the distance we would see from sampling noise alone. Distances between different cuisines
    only mean something to the extent that they are larger than this floor.
    Only cuisines with at least 2 x sample_size recipes can be used.
    """
    labels = np.asarray(cuisine_labels)
    rows = []
    for cuisine in cuisines:
        idx = np.where(labels == cuisine)[0]
        if len(idx) < 2 * sample_size:
            continue
        distances = []
        for seed in seeds:
            shuffled = np.random.default_rng(seed).permutation(idx)
            first = bigram_distribution([sequences[i] for i in shuffled[:sample_size]])
            second = bigram_distribution([sequences[i] for i in shuffled[sample_size:2 * sample_size]])
            keys = sorted(set(first) | set(second))
            distances.append(jensenshannon([first[k] for k in keys], [second[k] for k in keys], base=2))
        rows.append({"cuisine": cuisine, "js_same_cuisine": float(np.mean(distances))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ classification

def classify(X: np.ndarray, y: np.ndarray, seed: int, n_splits: int = 5) -> dict:
    """Stratified k-fold CV of logistic regression (balanced class weights) vs a majority-class baseline."""
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    model = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    predicted = cross_val_predict(model, X, y, cv=folds, n_jobs=-1)
    baseline = cross_val_predict(DummyClassifier(strategy="most_frequent"), X, y, cv=folds)
    return {"macro_f1": f1_score(y, predicted, average="macro"),
            "accuracy": accuracy_score(y, predicted),
            "baseline_macro_f1": f1_score(y, baseline, average="macro"),
            "baseline_accuracy": accuracy_score(y, baseline),
            "chance_accuracy": 1 / len(set(y)),
            "n_recipes": len(y), "n_classes": len(set(y)),
            "predicted": predicted}


def equal_size_sample(y: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Indices of `per_class` random recipes from every class (removes the size imbalance)."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.where(y == c)[0], size=per_class, replace=False)
                           for c in sorted(set(y))])


def top_coefficients(X: np.ndarray, y: np.ndarray, feature_names: list[str], k: int) -> pd.DataFrame:
    """Fit on all data and list, for each cuisine, the k features with the largest positive weight."""
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
    rows = []
    for c_idx, cuisine in enumerate(model.classes_):
        best = np.argsort(-model.coef_[c_idx])[:k]
        for rank, f in enumerate(best, start=1):
            rows.append({"cuisine": cuisine, "rank": rank, "feature": feature_names[f],
                         "weight": model.coef_[c_idx, f]})
    return pd.DataFrame(rows)
