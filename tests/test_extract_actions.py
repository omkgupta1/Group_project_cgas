"""Tests for preprocessing and cooking-action extraction (Deliverable 1)."""

import pytest

from cookproc.extract_actions import ActionExtractor, collapse_repeats, load_lexicon
from cookproc.preprocess import fix_punctuation, split_into_chunks
from cookproc.utils import project_path

LEXICON_PATH = project_path("resources/cooking_actions.yaml")


@pytest.fixture(scope="module")
def extractor():
    return ActionExtractor(LEXICON_PATH)


def test_lexicon_loads_and_every_action_has_a_known_family():
    lexicon = load_lexicon(LEXICON_PATH)
    assert lexicon["word_to_action"]["chop"] == "CHOP"
    assert set(lexicon["action_to_family"].values()) <= set(lexicon["families"])
    assert all(action in lexicon["action_to_family"] for action in lexicon["phrases"].values())


def test_fix_punctuation():
    assert fix_punctuation("drain , let cool , and cut") == "drain, let cool, and cut"


def test_split_into_chunks():
    assert split_into_chunks("boil the pasta. drain, then toss with sauce") == \
        ["boil the pasta.", "drain", "toss with sauce"]


def test_readme_example(extractor):
    text = ["Chop the onions and fry them in oil. Add tomatoes and simmer for 10 minutes."]
    assert extractor.extract_sequence(text) == ["CHOP", "FRY", "ADD", "SIMMER"]


def test_lowercase_foodcom_style(extractor):
    assert extractor.extract_sequence(["drain , let cool , and cut each potato into 8 slices"]) == \
        ["DRAIN", "COOL", "CUT"]


def test_mis_tagged_imperatives(extractor):
    # spaCy tags these first words as nouns/adjectives; rule A must still find them
    assert extractor.extract_sequence(["brown ground beef in large pot", "season with salt"]) == ["BROWN", "SEASON"]


def test_phrases(extractor):
    assert extractor.extract_sequence(["bring the water to a boil"]) == ["BOIL"]
    assert extractor.extract_sequence(["deep-fry until crisp"]) == ["DEEP_FRY"]
    assert extractor.extract_sequence(["set aside"]) == ["REST"]
    assert extractor.extract_sequence(["cut in half"]) == ["CUT"]


def test_ignored_expressions(extractor):
    assert extractor.extract_sequence(["add brown sugar and cream cheese"]) == ["ADD"]
    assert extractor.extract_sequence(["reduce heat and simmer"]) == ["SIMMER"]
    assert extractor.extract_sequence(["combine flour and baking soda"]) == ["COMBINE"]


def test_non_actions(extractor):
    assert extractor.extract_sequence(["enjoy !", "serves 4", "before serving , chill"]) == ["CHILL"]


def test_accompanying_gerund(extractor):
    assert extractor.extract_sequence(["simmer , stirring occasionally"]) == ["SIMMER", "STIR"]


def test_collapse_repeats():
    assert collapse_repeats(["STIR", "STIR", "ADD", "STIR"]) == ["STIR", "ADD", "STIR"]
    assert collapse_repeats([]) == []


def test_first_word_baseline():
    baseline = ActionExtractor(LEXICON_PATH, method="first_word")
    assert baseline.extract_sequence(["chop the onions and fry them"]) == ["CHOP"]
