"""Tests for fingerprints (D2), patterns (D2) and the complexity index (D4)."""

import numpy as np
import pandas as pd
import pytest

from cookproc.complexity import (complexity_components, count_heat_stages, fit_cpci, score_cpci,
                                 select_components, shannon_entropy)
from cookproc.extract_actions import load_lexicon
from cookproc.fingerprint import (analysis_sequence, build_fingerprints, family_profile,
                                  family_transitions, fingerprint_new_recipe)
from cookproc.patterns import contains_pattern, mine_patterns
from cookproc.utils import project_path

LEXICON = load_lexicon(project_path("resources/cooking_actions.yaml"))
A2F = LEXICON["action_to_family"]
FAMILIES = LEXICON["families"]

RECIPE_A = ["CHOP", "FRY", "SERVE"]
RECIPE_B = ["MARINATE", "ROAST", "GRIND", "FRY", "SIMMER", "GARNISH"]
TOY = [RECIPE_A, RECIPE_B, ["MIX", "BAKE", "COOL"], ["BOIL", "DRAIN", "TOSS", "SERVE"],
       ["CHOP", "SAUTE", "ADD", "SIMMER", "SERVE"], ["WHISK", "FOLD", "BAKE"]]


# ------------------------------------------------------------------ fingerprints

def test_analysis_sequence_removes_setup_and_repeats():
    assert analysis_sequence(["PREHEAT", "STIR", "STIR", "BAKE"], A2F, ["SETUP"]) == ["STIR", "BAKE"]


def test_family_profile_rows_sum_to_one():
    profile = family_profile(TOY, A2F, FAMILIES)
    assert profile.shape == (len(TOY), len(FAMILIES))
    assert np.allclose(profile.sum(axis=1), 1.0)


def test_family_transition_shape_and_rows():
    trans = family_transitions([["CHOP", "FRY", "SERVE"]], A2F, FAMILIES)
    assert trans.shape == (1, len(FAMILIES) ** 2)
    matrix = trans[0].reshape(len(FAMILIES), len(FAMILIES))
    assert matrix[FAMILIES.index("PREP"), FAMILIES.index("HEAT_FAT")] == 1.0


def test_fingerprint_shapes_and_new_recipe_matches():
    fp = build_fingerprints(TOY, A2F, FAMILIES, ngram_min_recipes=1)
    n_actions = len(fp["action_names"])
    assert fp["combined"].shape == (len(TOY), n_actions + len(FAMILIES) + len(FAMILIES) ** 2)
    assert np.allclose(np.linalg.norm(fp["combined"], axis=1), 1.0, atol=1e-5)
    # scoring a known recipe again as a "new" recipe must give the same fingerprint
    again = fingerprint_new_recipe(RECIPE_B, fp["action_names"], fp["idf"], A2F, FAMILIES)
    assert np.allclose(again, fp["combined"][1], atol=1e-5)


# ------------------------------------------------------------------ patterns

def test_contains_pattern_allows_gaps():
    assert contains_pattern(["CHOP", "FRY", "ADD", "SIMMER"], ["CHOP", "SIMMER"])
    assert not contains_pattern(["SIMMER", "CHOP"], ["CHOP", "SIMMER"])


def test_mine_patterns_support():
    table = mine_patterns(TOY, min_support=0.3, min_length=2, max_length=3)
    row = table[table["pattern"] == "CHOP > SERVE"]
    assert len(row) == 1 and row["n_recipes"].iloc[0] == 2


# ------------------------------------------------------------------ complexity

def test_entropy():
    assert shannon_entropy(["A", "A"]) == 0
    assert shannon_entropy(["A", "B"]) == pytest.approx(1.0)


def test_heat_stage_rule():
    stages = lambda seq: count_heat_stages([A2F[a] for a in seq])
    assert stages(["ROAST", "GRIND", "FRY", "SIMMER"]) == 2
    assert stages(["FRY", "ADD", "SIMMER"]) == 1
    assert stages(["BOIL", "DRAIN", "BAKE"]) == 2
    assert stages(["CHOP", "MIX"]) == 0


def test_recipe_a_is_simpler_than_recipe_b():
    comp = pd.DataFrame([complexity_components(s, A2F) for s in TOY])
    kept, _ = select_components(comp)
    params = fit_cpci(comp, kept)
    scores = score_cpci(comp, params)
    assert scores.loc[0, "cpci"] < scores.loc[1, "cpci"]
    assert scores.loc[0, "cpci_pca"] < scores.loc[1, "cpci_pca"]
    assert scores["cpci"].between(0, 100).all()
