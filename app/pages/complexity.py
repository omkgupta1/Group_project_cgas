"""Complexity: CPCI distributions by cuisine and course, CPCI vs time, and one recipe's breakdown."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import app_data as data
import style
from cookproc.plotting import CATEGORICAL

style.page_header("Process complexity", "Cooking Process Complexity",
                  "The Cooking Process Complexity Index (CPCI) scores how demanding a recipe's process is, from 0 to 100.")
components = data.table("cpci_components")
kept = components.loc[components["kept"], "component"].tolist()
st.caption(f"CPCI = mean of the standardized components {', '.join(kept)} (1st-99th percentile clipped), "
           "rescaled to 0-100. Components that correlated > 0.9 with a kept one were dropped:")
st.dataframe(components, hide_index=True, width="stretch")

recipes = data.recipes()
tab1, tab2, tab3 = st.tabs(["By cuisine / course", "CPCI vs cooking time", "One recipe"])

with tab1:
    summary = data.table("cpci_by_cuisine").rename(columns={"Unnamed: 0": "cuisine"})
    order = summary.sort_values("50%")["cuisine"].tolist()
    part = recipes[recipes["cuisine"].isin(order)]
    fig = px.box(part, x="cpci", y="cuisine", category_orders={"cuisine": order[::-1]}, points=False,
                 color_discrete_sequence=[CATEGORICAL[0]])
    fig.update_layout(height=750, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="CPCI",
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    kw = data.table("cpci_kruskal").set_index("Unnamed: 0")["0"]
    st.caption(f"Boxes drawn from the app sample (≤600 recipes per cuisine). Kruskal-Wallis on all recipes: "
               f"H = {float(kw['H']):.0f}, p = {float(kw['p_value']):.1e}, effect size ε² = "
               f"{float(kw['epsilon_squared']):.3f}; {int(float(kw['significant_pairs']))} of "
               f"{int(float(kw['total_pairs']))} cuisine pairs differ (Dunn, Holm-corrected).")
    course = data.table("cpci_by_course").rename(columns={"Unnamed: 0": "course"})
    fig = go.Figure(go.Bar(x=course["50%"], y=course["course"], orientation="h", marker_color=CATEGORICAL[0],
                           customdata=course["count"],
                           hovertemplate="%{y}: median %{x:.1f} (%{customdata:,} recipes)<extra></extra>"))
    fig.update_layout(height=380, title="Median CPCI by course", margin=dict(l=0, r=0, t=40, b=0),
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

with tab2:
    corr = data.table("cpci_correlations")
    st.dataframe(corr.round(3), hide_index=True, width="stretch")
    sample = recipes.dropna(subset=["total_minutes"]).sample(5000, random_state=42)
    fig = px.scatter(sample, x="total_minutes", y="cpci", log_x=True, opacity=0.25, hover_name="title",
                     color_discrete_sequence=[CATEGORICAL[0]])
    fig.update_traces(marker_size=5)
    fig.update_layout(height=450, xaxis_title="Total minutes (log scale)", yaxis_title="CPCI",
                      margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.caption("5,000 random recipes. Spearman correlations above are computed on all recipes.")

with tab3:
    query = st.text_input("Search a recipe title", "pad thai")
    hits = recipes[recipes["title"].str.contains(query, case=False, na=False, regex=False)].head(50)
    if hits.empty:
        st.warning("No recipe found.")
        st.stop()
    choice = st.selectbox("Recipe", hits.index, format_func=lambda i: recipes.loc[i, "title"])
    r = recipes.loc[choice]
    st.markdown(data.flow_html(r["seq"]), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("CPCI", f"{r['cpci']:.0f}")
    c2.metric("Percentile", f"{r['cpci_percentile']:.0f}%")
    params = data.json_file("complexity_params")
    z = {c: (min(max(r[c], params["low"][c]), params["high"][c]) - params["mean"][c]) / params["std"][c]
         for c in params["columns"]}
    fig = go.Figure(go.Bar(x=list(z.values()), y=list(z.keys()), orientation="h",
                           marker_color=["#2a78d6" if v >= 0 else "#eb6834" for v in z.values()],
                           customdata=[r[c] for c in z], hovertemplate="%{y}: value %{customdata}, z = %{x:.2f}<extra></extra>"))
    fig.update_layout(height=300, title="Component breakdown (z-score vs all recipes)",
                      margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame({"component": list(z), "value": [r[c] for c in z]}), hide_index=True)
