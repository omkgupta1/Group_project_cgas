"""Cached loading of the app's data (app/data/, built by scripts/06_build_app_data.py) and shared helpers."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from cookproc.extract_actions import ActionExtractor, load_lexicon
from cookproc.plotting import FAMILY_COLORS, FAMILY_ORDER

APP_DIR = Path(__file__).resolve().parent
DATA = APP_DIR / "data"
LEXICON_PATH = APP_DIR.parent / "resources" / "cooking_actions.yaml"


@st.cache_data
def recipes() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "recipes_app.parquet")
    df["seq"] = df["seq"].apply(list)
    df["steps"] = df["steps"].apply(list)
    return df


@st.cache_data
def fingerprints() -> np.ndarray:
    return np.load(DATA / "fingerprints_app.npy").astype(np.float32)


@st.cache_data
def table(name: str) -> pd.DataFrame:
    """A result table copied from reports/ (e.g. 'cuisine_top_techniques')."""
    return pd.read_csv(DATA / f"{name}.csv")


@st.cache_data
def parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


@st.cache_data
def json_file(name: str) -> dict:
    with open(DATA / f"{name}.json") as f:
        return json.load(f)


@st.cache_data
def lexicon() -> dict:
    return load_lexicon(LEXICON_PATH)


@st.cache_resource
def extractor() -> ActionExtractor:
    """The spaCy-based extractor is loaded once and shared by all pages."""
    return ActionExtractor(LEXICON_PATH, method="spacy_rules")


def cuisines() -> list[str]:
    return sorted(recipes()["cuisine"].dropna().unique())


def family_of(action: str) -> str:
    return lexicon()["action_to_family"].get(action, "SETUP")


def flow_html(sequence: list[str]) -> str:
    """Action sequence as coloured chips joined by arrows (colour = technique family)."""
    chips = []
    for action in sequence:
        color = FAMILY_COLORS[family_of(action)]
        chips.append(f"<span style='background:{color};color:white;padding:2px 8px;border-radius:10px;"
                     f"font-size:0.85em;font-weight:600;white-space:nowrap'>{action}</span>")
    return "<div style='line-height:2.2'>" + " → ".join(chips) + "</div>" if chips else "<i>no actions found</i>"


def family_legend_html() -> str:
    items = [f"<span style='display:inline-block;width:10px;height:10px;background:{FAMILY_COLORS[f]};"
             f"border-radius:2px;margin:0 4px 0 10px'></span>{f}" for f in FAMILY_ORDER]
    return "<div style='font-size:0.8em;color:#52514e'>" + "".join(items) + "</div>"
