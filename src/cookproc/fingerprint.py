"""Deliverable 2 (part 1): the "preparation fingerprint" of a recipe.

A fingerprint describes HOW a recipe is cooked, using only its action sequence:

  bag of actions      which actions occur, TF-IDF weighted (rare, specific actions like TEMPER count more
                      than ADD, which is in almost every recipe)
  family profile      share of each technique family (10 numbers that sum to 1)
  action n-grams      ordered pairs and triples, e.g. "CHOP>FRY", "FRY>ADD>SIMMER"
                      (bigram counts are the recipe's action-level transition counts)
  family transitions  first-order Markov chain over families: P(next family | current family), 10x10 = 100 numbers
  positions           mean relative position (0 = first step, 1 = last step) of each family; -1 if absent

The COMBINED fingerprint used for clustering and similarity joins three blocks
[bag of actions | family profile | family transitions], each scaled to length 1, so each block
has the same weight in the cosine similarity.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from cookproc.extract_actions import collapse_repeats


# ------------------------------------------------------------------ preparing sequences

def analysis_sequence(actions: list[str], action_to_family: dict, exclude_families: list[str]) -> list[str]:
    """Remove actions of excluded families (e.g. SETUP) and then merge repeated neighbours."""
    kept = [a for a in actions if action_to_family.get(a) not in exclude_families]
    return collapse_repeats(kept)


def _identity(tokens):
    """Used as CountVectorizer analyzer: the sequence is already a list of tokens."""
    return tokens


def _ngrams(tokens, n_min=2, n_max=3):
    """All ordered n-grams of a sequence, written as 'A>B' or 'A>B>C'."""
    grams = []
    for n in range(n_min, n_max + 1):
        for i in range(len(tokens) - n + 1):
            grams.append(">".join(tokens[i:i + n]))
    return grams


# ------------------------------------------------------------------ fingerprint parts

def bag_of_actions(sequences: list[list[str]]) -> tuple[sparse.csr_matrix, list[str], np.ndarray]:
    """TF-IDF weighted action counts.

    Returns (matrix n_recipes x n_actions, action names, idf weights). The idf weights are saved so a
    new recipe (e.g. pasted into the app) can be put on exactly the same scale.
    """
    counter = CountVectorizer(analyzer=_identity, lowercase=False)
    counts = counter.fit_transform(sequences)
    transformer = TfidfTransformer().fit(counts)
    return transformer.transform(counts).tocsr(), list(counter.get_feature_names_out()), transformer.idf_


def ngram_matrix(sequences: list[list[str]], min_recipes: int = 20) -> tuple[sparse.csr_matrix, list[str]]:
    """Counts of ordered action bigrams and trigrams. Rare n-grams (< min_recipes recipes) are dropped."""
    counter = CountVectorizer(analyzer=_ngrams, lowercase=False, min_df=min_recipes)
    counts = counter.fit_transform(sequences)
    return counts.tocsr(), list(counter.get_feature_names_out())


def family_profile(sequences: list[list[str]], action_to_family: dict, families: list[str]) -> np.ndarray:
    """Share of each family in each recipe (rows sum to 1; all zeros for an empty recipe)."""
    index = {f: i for i, f in enumerate(families)}
    profile = np.zeros((len(sequences), len(families)), dtype=np.float32)
    for row, seq in enumerate(sequences):
        for action in seq:
            profile[row, index[action_to_family[action]]] += 1
        if seq:
            profile[row] /= len(seq)
    return profile


def family_transitions(sequences: list[list[str]], action_to_family: dict, families: list[str]) -> np.ndarray:
    """Per recipe, the 10x10 family transition matrix P(next | current), flattened to 100 numbers.

    Each row of the 10x10 matrix is normalized to sum to 1 (rows of families that never occur stay 0).
    """
    index = {f: i for i, f in enumerate(families)}
    k = len(families)
    out = np.zeros((len(sequences), k * k), dtype=np.float32)
    for row, seq in enumerate(sequences):
        matrix = np.zeros((k, k), dtype=np.float32)
        fams = [index[action_to_family[a]] for a in seq]
        for current, nxt in zip(fams, fams[1:]):
            matrix[current, nxt] += 1
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
        out[row] = matrix.ravel()
    return out


def family_positions(sequences: list[list[str]], action_to_family: dict, families: list[str]) -> np.ndarray:
    """Mean relative position (0 = start, 1 = end) of each family in each recipe; -1 if the family is absent."""
    out = np.full((len(sequences), len(families)), -1.0, dtype=np.float32)
    for row, seq in enumerate(sequences):
        if not seq:
            continue
        last = max(len(seq) - 1, 1)
        for f_idx, family in enumerate(families):
            positions = [i / last for i, a in enumerate(seq) if action_to_family[a] == family]
            if positions:
                out[row, f_idx] = np.mean(positions)
    return out


def combined_fingerprint(bag: sparse.csr_matrix, profile: np.ndarray, transitions: np.ndarray) -> np.ndarray:
    """Join [bag | profile | transitions] with each block scaled to unit length (equal weight per block)."""
    blocks = [normalize(bag).toarray(), normalize(profile), normalize(transitions)]
    return normalize(np.hstack(blocks).astype(np.float32))


def build_fingerprints(sequences: list[list[str]], action_to_family: dict, families: list[str],
                       ngram_min_recipes: int = 20) -> dict:
    """Compute every fingerprint part for a list of (already cleaned) action sequences."""
    bag, action_names, idf = bag_of_actions(sequences)
    ngrams, ngram_names = ngram_matrix(sequences, min_recipes=ngram_min_recipes)
    profile = family_profile(sequences, action_to_family, families)
    transitions = family_transitions(sequences, action_to_family, families)
    positions = family_positions(sequences, action_to_family, families)
    return {
        "bag": bag, "action_names": action_names, "idf": idf,
        "ngrams": ngrams, "ngram_names": ngram_names,
        "profile": profile, "transitions": transitions, "positions": positions,
        "combined": combined_fingerprint(bag, profile, transitions),
    }


def fingerprint_new_recipe(sequence: list[str], action_names: list[str], idf: list[float],
                           action_to_family: dict, families: list[str]) -> np.ndarray:
    """Combined fingerprint of ONE new sequence, using the vocabulary and idf learned on the dataset.

    Actions that were never seen in the dataset are ignored in the bag-of-actions block.
    """
    position = {a: i for i, a in enumerate(action_names)}
    counts = np.zeros((1, len(action_names)), dtype=np.float32)
    for action in sequence:
        if action in position:
            counts[0, position[action]] += 1
    bag = sparse.csr_matrix(counts * np.asarray(idf, dtype=np.float32))
    profile = family_profile([sequence], action_to_family, families)
    transitions = family_transitions([sequence], action_to_family, families)
    return combined_fingerprint(bag, profile, transitions)[0]


def fingerprint_table(recipe_ids: list[int], fp: dict, families: list[str]) -> pd.DataFrame:
    """Readable per-recipe table: family shares and family positions as named columns."""
    table = pd.DataFrame({"recipe_id": recipe_ids})
    for i, family in enumerate(families):
        table[f"share_{family}"] = fp["profile"][:, i]
    for i, family in enumerate(families):
        table[f"position_{family}"] = fp["positions"][:, i]
    return table
