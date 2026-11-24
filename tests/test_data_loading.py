"""Tests for the cleaning and cuisine/course rules in data_loading.py."""

from cookproc.data_loading import (assign_course, assign_cuisine, clean_steps,
                                   load_cuisine_map, parse_list)
from cookproc.utils import project_path

CUISINE_MAP = load_cuisine_map(project_path("resources/cuisine_map.yaml"))


def test_parse_list_reads_list_string():
    assert parse_list("['chop onions', 'fry']") == ["chop onions", "fry"]


def test_parse_list_handles_bad_input():
    assert parse_list(None) == []
    assert parse_list("not a list [") == []


def test_clean_steps_removes_empty_and_extra_spaces():
    assert clean_steps(["  chop   onions ", "", "   "]) == ["chop onions"]


def test_single_cuisine_tag():
    assert assign_cuisine(["easy", "italian"], CUISINE_MAP) == "italian"


def test_subregion_merges_into_parent():
    assert assign_cuisine(["american", "southern-united-states", "cajun"], CUISINE_MAP) == "american"


def test_specific_tag_wins_over_parent():
    assert assign_cuisine(["american", "southwestern-united-states", "tex-mex"], CUISINE_MAP) == "tex-mex"
    assert assign_cuisine(["african", "moroccan"], CUISINE_MAP) == "moroccan"
    assert assign_cuisine(["caribbean", "central-american", "cuban"], CUISINE_MAP) == "caribbean"


def test_two_different_cuisines_give_none():
    assert assign_cuisine(["italian", "mexican"], CUISINE_MAP) is None


def test_broad_continent_tags_are_ignored():
    assert assign_cuisine(["north-american", "asian", "european"], CUISINE_MAP) is None


def test_course_uses_priority_order():
    priority = CUISINE_MAP["course_priority"]
    assert assign_course(["lunch", "main-dish"], priority) == "main-dish"
    assert assign_course(["desserts", "snacks"], priority) == "desserts"
    assert assign_course(["easy"], priority) is None
