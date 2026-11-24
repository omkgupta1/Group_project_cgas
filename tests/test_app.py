"""Smoke test: every page of the Streamlit app runs without an exception (needs app/data/)."""

import sys
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
PAGES = ["recipe_analyzer", "cuisine_explorer", "compare_cuisines", "pattern_explorer",
         "compare_recipes", "complexity", "about"]

pytestmark = pytest.mark.skipif(not (APP_DIR / "data" / "recipes_app.parquet").exists(),
                                reason="app/data not built (run scripts/06_build_app_data.py)")


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    from streamlit.testing.v1 import AppTest
    sys.path.insert(0, str(APP_DIR))          # pages import app_data from the app folder
    app = AppTest.from_file(str(APP_DIR / "pages" / f"{page}.py"), default_timeout=120).run()
    assert not app.exception, app.exception[0].value
