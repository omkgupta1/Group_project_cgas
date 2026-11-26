"""Pattern Explorer: frequent preparation sequences, filtered by cuisine, support and length."""

import streamlit as st

import app_data as data
import style
from cookproc.patterns import contains_pattern

style.page_header("Preparation patterns", "Pattern Explorer",
                  "Frequent sequential patterns mined with PrefixSpan. A pattern matches a recipe if its actions "
                  "occur in that order (other actions may come in between). Support = share of recipes that contain it.")

support = data.parquet("pattern_support")
c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
group = c1.selectbox("Cuisine", ["(all)"] + data.cuisines())
min_support = c2.slider("Minimum support", 0.0, 0.5, 0.05, 0.01, format="%.2f")
lengths = c3.slider("Pattern length", 2, 4, (2, 4))
informative = c4.checkbox("Only all-different actions", value=True,
                          help="Hide patterns such as ADD > ADD > STIR that repeat an action.")

view = support[(support["cuisine"] == group) & (support["support"] >= min_support)
               & support["length"].between(*lengths)]
if informative:
    view = view[view["informative"]]
overall = support[support["cuisine"] == "(all)"].set_index("pattern")["support"]
view = view.assign(support_all=view["pattern"].map(overall))
view = view.assign(lift=view["support"] / view["support_all"]).sort_values("support", ascending=False)

st.write(f"**{len(view)} patterns**")
shown = view[["pattern", "length", "support", "support_all", "lift"]].copy()
st.dataframe(shown, hide_index=True, width="stretch", height=380,
             column_config={"support": st.column_config.ProgressColumn("support", format="percent",
                                                                        min_value=0, max_value=1),
                            "support_all": st.column_config.NumberColumn("support (all recipes)", format="percent"),
                            "lift": st.column_config.NumberColumn(format="%.2f")})

# ------------------------------------------------------------------ examples for one pattern
st.subheader("Example recipes")
if view.empty:
    st.info("No pattern matches the filters.")
    st.stop()
pattern = st.selectbox("Pattern", view["pattern"].tolist())
parts = pattern.split(" > ")
recipes = data.recipes()
if group != "(all)":
    recipes = recipes[recipes["cuisine"] == group]
matches = recipes[recipes["seq"].apply(lambda s: contains_pattern(s, parts))]
st.caption(f"{len(matches):,} of {len(recipes):,} recipes in the app sample contain {pattern}.")
for _, r in matches.sample(min(5, len(matches)), random_state=42).iterrows():
    with st.expander(f"{r['title']}  ({r['cuisine'] or 'no cuisine'})"):
        st.markdown(data.flow_html(r["seq"]), unsafe_allow_html=True)
        for i, step in enumerate(r["steps"], start=1):
            st.write(f"{i}. {step}")
