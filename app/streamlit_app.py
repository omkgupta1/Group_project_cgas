"""Interactive Cooking Technique Explorer (Deliverable 5).

Run from the project root:  streamlit run app/streamlit_app.py
Needs app/data/ (built by scripts/06_build_app_data.py).
"""

import sys
from pathlib import Path

import streamlit as st

# Make the project library (src/cookproc) importable even without `pip install -e .`,
# so the app also runs on Streamlit Community Cloud.
SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import style  # noqa: E402  (imports cookproc, so it must come after the line above)

st.set_page_config(page_title="Cooking Technique Explorer", page_icon="🍳", layout="wide")
style.apply()

pages = st.navigation({
    "Analyse": [
        st.Page("pages/recipe_analyzer.py", title="Recipe Analyzer", icon=":material/edit_note:", default=True),
        st.Page("pages/compare_recipes.py", title="Compare Recipes", icon=":material/compare_arrows:"),
    ],
    "Explore": [
        st.Page("pages/cuisine_explorer.py", title="Cuisine Explorer", icon=":material/public:"),
        st.Page("pages/compare_cuisines.py", title="Compare Cuisines", icon=":material/balance:"),
        st.Page("pages/pattern_explorer.py", title="Pattern Explorer", icon=":material/route:"),
        st.Page("pages/complexity.py", title="Complexity", icon=":material/speed:"),
    ],
    "Project": [
        st.Page("pages/about.py", title="About", icon=":material/info:"),
    ],
})
style.sidebar_card()
pages.run()
