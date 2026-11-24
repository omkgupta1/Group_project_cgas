"""Interactive Cooking Technique Explorer (Deliverable 5).

Run from the project root:  streamlit run app/streamlit_app.py
Needs app/data/ (built by scripts/06_build_app_data.py).
"""

import streamlit as st

st.set_page_config(page_title="Cooking Technique Explorer", page_icon="🍳", layout="wide")

pages = st.navigation([
    st.Page("pages/recipe_analyzer.py", title="Recipe Analyzer", icon="🔍", default=True),
    st.Page("pages/cuisine_explorer.py", title="Cuisine Explorer", icon="🌍"),
    st.Page("pages/compare_cuisines.py", title="Compare Cuisines", icon="⚖️"),
    st.Page("pages/pattern_explorer.py", title="Pattern Explorer", icon="🧩"),
    st.Page("pages/compare_recipes.py", title="Compare Recipes", icon="🔀"),
    st.Page("pages/complexity.py", title="Complexity", icon="📈"),
    st.Page("pages/about.py", title="About", icon="ℹ️"),
])
pages.run()
