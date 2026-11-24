"""Deliverable 4: Cooking Process Complexity Index (CPCI).

Components, computed on the analysis sequence (SETUP removed, repeated neighbours merged):

  n_actions           length of the sequence
  n_unique_actions    number of different actions
  action_entropy      Shannon entropy (bits) of the action distribution: high when many actions
                      are used about equally often, 0 when one action is repeated
  n_families          number of different technique families used
  n_heat_stages       number of separate heating episodes (rule below)
  n_family_switches   how many times the family changes from one action to the next
  n_unique_bigrams    number of different action transitions (A -> B)

Heat-stage rule: walk along the sequence; a stage starts at the first heat action (any HEAT_* family)
and continues through heat actions and COMBINE actions (adding/stirring into the same pot); any other
action (cutting, draining, cooling, assembling, serving ...) ends the stage.
    ROAST -> GRIND -> FRY -> SIMMER   = 2 stages (ROAST | FRY, SIMMER)
    FRY -> ADD -> SIMMER              = 1 stage  (adding to the same pan)
    BOIL -> DRAIN -> BAKE             = 2 stages

CPCI (main version): clip each component to its 1st-99th percentile, turn it into a z-score,
average the z-scores, and rescale the average to 0-100 (0 = simplest recipe in the data).
CPCI_pca (check version): the first principal component of the same z-scores, also rescaled to 0-100.
"""

import math
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

COMPONENTS = ["n_actions", "n_unique_actions", "action_entropy", "n_families",
              "n_heat_stages", "n_family_switches", "n_unique_bigrams"]


# ------------------------------------------------------------------ components

def shannon_entropy(items: list[str]) -> float:
    """Entropy in bits: -sum p * log2(p) over the distinct items."""
    if not items:
        return 0.0
    counts = Counter(items)
    total = len(items)
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def count_heat_stages(families: list[str]) -> int:
    """Number of separate heating episodes (see the rule in the module docstring)."""
    stages = 0
    in_stage = False
    for family in families:
        if family.startswith("HEAT"):
            if not in_stage:
                stages += 1
                in_stage = True
        elif family != "COMBINE":
            in_stage = False
    return stages


def count_switches(families: list[str]) -> int:
    """How often the family changes between neighbouring actions."""
    return sum(1 for a, b in zip(families, families[1:]) if a != b)


def complexity_components(sequence: list[str], action_to_family: dict) -> dict:
    """All CPCI components for one action sequence."""
    families = [action_to_family[a] for a in sequence]
    return {
        "n_actions": len(sequence),
        "n_unique_actions": len(set(sequence)),
        "action_entropy": shannon_entropy(sequence),
        "n_families": len(set(families)),
        "n_heat_stages": count_heat_stages(families),
        "n_family_switches": count_switches(families),
        "n_unique_bigrams": len(set(zip(sequence, sequence[1:]))),
    }


# ------------------------------------------------------------------ choosing components

# Priority used when two components are nearly identical: simpler / more basic measures first.
PRIORITY = ["n_actions", "action_entropy", "n_families", "n_heat_stages",
            "n_unique_actions", "n_family_switches", "n_unique_bigrams"]


def select_components(components: pd.DataFrame, threshold: float = 0.9) -> tuple[list[str], pd.DataFrame]:
    """Drop near-duplicate components so no aspect of complexity is counted twice.

    Go through PRIORITY in order and keep a component only if its absolute Pearson correlation
    with every component kept so far is at most `threshold`. Returns (kept columns, decision table).
    """
    corr = components[PRIORITY].corr()
    kept, rows = [], []
    for column in PRIORITY:
        clashes = {k: corr.loc[column, k] for k in kept if abs(corr.loc[column, k]) > threshold}
        if clashes:
            worst = max(clashes, key=lambda k: abs(clashes[k]))
            rows.append({"component": column, "kept": False,
                         "reason": f"|r| = {abs(clashes[worst]):.2f} with {worst}"})
        else:
            kept.append(column)
            rows.append({"component": column, "kept": True, "reason": ""})
    return kept, pd.DataFrame(rows)


# ------------------------------------------------------------------ index

def fit_cpci(components: pd.DataFrame, columns: list[str]) -> dict:
    """Learn everything needed to score a recipe: clipping bounds, means, stds, PCA, and 0-100 scaling.

    The returned dict is saved as JSON so the app can score a NEW recipe on the same scale.
    """
    low = components[columns].quantile(0.01)
    high = components[columns].quantile(0.99)
    clipped = components[columns].clip(low, high, axis=1)
    mean, std = clipped.mean(), clipped.std()
    z = (clipped - mean) / std

    raw_mean = z.mean(axis=1)
    pca = PCA(n_components=1).fit(z.values)
    loadings = pca.components_[0]
    if loadings.sum() < 0:                 # make "higher = more complex" for the PCA version too
        loadings = -loadings
    raw_pca = z.values @ loadings

    return {"columns": columns,
            "low": low.to_dict(), "high": high.to_dict(), "mean": mean.to_dict(), "std": std.to_dict(),
            "pca_loadings": dict(zip(columns, loadings.tolist())),
            "pca_explained_variance": float(pca.explained_variance_ratio_[0]),
            "mean_min": float(raw_mean.min()), "mean_max": float(raw_mean.max()),
            "pca_min": float(raw_pca.min()), "pca_max": float(raw_pca.max())}


def score_cpci(components: pd.DataFrame, params: dict) -> pd.DataFrame:
    """CPCI (mean of z-scores) and CPCI_pca, both on a 0-100 scale, using fitted parameters."""
    cols = params["columns"]
    clipped = components[cols].clip(pd.Series(params["low"]), pd.Series(params["high"]), axis=1)
    z = (clipped - pd.Series(params["mean"])) / pd.Series(params["std"])
    raw_mean = z.mean(axis=1)
    raw_pca = z.values @ np.array([params["pca_loadings"][c] for c in cols])
    scale = lambda x, lo, hi: (100 * (x - lo) / (hi - lo)).clip(0, 100)
    return pd.DataFrame({
        "cpci": scale(raw_mean, params["mean_min"], params["mean_max"]),
        "cpci_pca": scale(pd.Series(raw_pca, index=components.index), params["pca_min"], params["pca_max"]),
    }, index=components.index)
