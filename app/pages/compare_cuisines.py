"""Compare Cuisines: technique distributions of 2-4 cuisines side by side."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import app_data as data
import style
from cookproc.plotting import CATEGORICAL, DIVERGING, FAMILY_ORDER

style.page_header("Cross-cuisine analysis", "Compare Cuisines",
                  "Put two to four cuisines side by side and compare how they cook, not what they cook with.")
chosen = st.multiselect("Pick 2-4 cuisines", data.cuisines(), default=["chinese", "indian", "italian", "mexican"],
                        max_selections=4)
if len(chosen) < 2:
    st.info("Pick at least two cuisines.")
    st.stop()
colors = {c: CATEGORICAL[i] for i, c in enumerate(chosen)}   # fixed order -> fixed colour per selection slot

# ------------------------------------------------------------------ family profiles
st.subheader("Technique-family profile")
profile = data.table("cuisine_family_profile")
families = [f for f in FAMILY_ORDER if f in set(profile["family"])]
fig = go.Figure()
for cuisine in chosen:
    p = profile[profile["cuisine"] == cuisine].set_index("family").loc[families]
    fig.add_bar(x=families, y=p["mean_share"], name=cuisine, marker_color=colors[cuisine],
                error_y=dict(type="data", symmetric=False, array=p["ci_high"] - p["mean_share"],
                             arrayminus=p["mean_share"] - p["ci_low"], color="#52514e", thickness=1))
fig.update_layout(barmode="group", height=380, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0),
                  legend=dict(orientation="h", y=1.1), plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig, width="stretch")
st.caption("Mean share of each family per recipe, with bootstrap 95% confidence intervals.")

# ------------------------------------------------------------------ action heatmap
st.subheader("Action usage")
usage = data.table("cuisine_action_usage").set_index("Unnamed: 0")
n_actions = st.slider("Actions shown", 10, 40, 25)
top_actions = usage.loc[chosen].max().sort_values(ascending=False).index[:n_actions]
values = usage.loc[chosen, top_actions]
fig = go.Figure(go.Heatmap(z=values.values, x=list(top_actions), y=chosen, colorscale=[
    [0, "#f3f7fd"], [0.3, "#8fb8ea"], [0.6, "#2a78d6"], [1, "#123c70"]],
    hovertemplate="%{y} · %{x}: %{z:.0%} of recipes<extra></extra>", colorbar=dict(tickformat=".0%")))
fig.update_layout(height=120 + 45 * len(chosen), margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig, width="stretch")
st.caption("Share of each cuisine's recipes that use the action at least once.")

# difference view for exactly two cuisines
if len(chosen) == 2:
    a, b = chosen
    diff = (usage.loc[a] - usage.loc[b]).sort_values()
    diff = diff[diff.abs() >= 0.02]
    shown = pd.concat([diff.head(10), diff.tail(10)])
    shown = shown[~shown.index.duplicated()]
    fig = go.Figure(go.Bar(x=shown.values, y=shown.index, orientation="h",
                           marker_color=[DIVERGING[5] if v > 0 else DIVERGING[1] for v in shown.values],
                           hovertemplate="%{y}: %{x:+.0%}<extra></extra>"))
    fig.update_layout(height=480, xaxis_tickformat="+.0%", margin=dict(l=0, r=0, t=30, b=0),
                      title=f"Used more in {a} (blue) / in {b} (orange), percentage points",
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ JS distance
st.subheader("How different are their processes?")
jsd = data.table("cuisine_js_distance").set_index("Unnamed: 0")
st.dataframe(jsd.loc[chosen, chosen].round(3), width="stretch")
st.caption("Jensen-Shannon distance between the cuisines' action-transition distributions "
           "(0 = identical, 1 = nothing in common), averaged over equal-size random samples.")
st.image(str(data.DATA / "cuisine_dendrogram.png"), caption="All cuisines clustered by JS distance (average linkage).")
