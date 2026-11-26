"""Cuisine Explorer: characteristic techniques and sequences of one cuisine, and its technique flow."""

import plotly.graph_objects as go
import streamlit as st

import app_data as data
import style
from cookproc.plotting import FAMILY_COLORS, FAMILY_ORDER, OTHER_GRAY

style.page_header("Cross-cuisine analysis", "Cuisine Explorer",
                  "What makes one cuisine's cooking process different: its characteristic techniques, "
                  "typical action sequences and how its techniques flow into each other.")
cuisine = st.selectbox("Cuisine", data.cuisines(), index=data.cuisines().index("indian"))

top = data.table("cuisine_top_techniques")
seqs = data.table("cuisine_characteristic_sequences")
profile = data.table("cuisine_family_profile")
n_recipes = int(profile.loc[profile["cuisine"] == cuisine, "n_recipes"].iloc[0])
st.caption(f"{n_recipes:,} recipes tagged {cuisine} (SETUP actions excluded).")

col1, col2 = st.columns(2)

# ------------------------------------------------------------------ characteristic techniques
with col1:
    st.subheader("Characteristic techniques")
    part = top[top["cuisine"] == cuisine].sort_values("z")
    fig = go.Figure(go.Bar(
        x=part["z"], y=part["action"], orientation="h",
        marker_color=[FAMILY_COLORS[data.family_of(a)] for a in part["action"]],
        customdata=part[["count"]], hovertemplate="%{y}: z = %{x:.1f} (used %{customdata[0]:,} times)<extra></extra>"))
    fig.add_vline(x=1.96, line_dash="dash", line_color="#52514e")
    fig.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0), xaxis_title="log-odds z-score vs other cuisines",
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008). "
               "z > 1.96 (dashed line) = used clearly more than in other cuisines. Colour = technique family.")

# ------------------------------------------------------------------ family profile vs all cuisines
with col2:
    st.subheader("Family profile vs average of all cuisines")
    wide = profile.pivot(index="family", columns="cuisine", values="mean_share")
    families = [f for f in FAMILY_ORDER if f in wide.index]
    this = profile[profile["cuisine"] == cuisine].set_index("family").loc[families]
    average = wide.loc[families].mean(axis=1)
    fig = go.Figure()
    fig.add_bar(y=families, x=average, orientation="h", name="all cuisines", marker_color=OTHER_GRAY)
    fig.add_bar(y=families, x=this["mean_share"], orientation="h", name=cuisine, marker_color="#2a78d6",
                error_x=dict(type="data", symmetric=False, array=this["ci_high"] - this["mean_share"],
                             arrayminus=this["mean_share"] - this["ci_low"], color="#52514e", thickness=1))
    fig.update_layout(barmode="group", height=380, margin=dict(l=0, r=10, t=10, b=0), xaxis_tickformat=".0%",
                      yaxis_autorange="reversed", legend=dict(orientation="h", y=1.08),
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Mean share of each family per recipe; error bars = bootstrap 95% confidence interval.")

# ------------------------------------------------------------------ characteristic sequences
st.subheader("Characteristic sequences")
part = seqs[seqs["cuisine"] == cuisine].head(12).copy()
if part.empty:
    st.info("No sequence passes the minimum support for this cuisine.")
else:
    part["support_in"] = (part["support_in"] * 100).round(1).astype(str) + "%"
    part["support_out"] = (part["support_out"] * 100).round(1).astype(str) + "%"
    part["lift"] = part["lift"].round(2)
    st.dataframe(part[["sequence", "n_recipes", "support_in", "support_out", "lift"]], hide_index=True,
                 width="stretch")
    st.caption("Contiguous action bigrams/trigrams. support_in = share of this cuisine's recipes containing it; "
               "support_out = share in the other cuisines; lift = support_in / support_out.")

# ------------------------------------------------------------------ technique flow (Sankey)
st.subheader("Technique flow")
n_links = st.slider("Number of transitions shown", 10, 50, 25)
trans = data.parquet("cuisine_transitions")
trans = trans[(trans["cuisine"] == cuisine) & (trans["from"] != trans["to"])].nlargest(n_links, "count")
# Left column = "from" actions, right column = "to" actions (so loops like ADD -> STIR -> ADD stay readable)
left = list(dict.fromkeys(trans["from"]))
right = list(dict.fromkeys(trans["to"]))
labels = left + right
colors = [FAMILY_COLORS[data.family_of(a)] for a in labels]
fig = go.Figure(go.Sankey(
    node=dict(label=labels, color=colors, pad=12, thickness=14),
    link=dict(source=[left.index(a) for a in trans["from"]],
              target=[len(left) + right.index(b) for b in trans["to"]],
              value=trans["count"], color=[FAMILY_COLORS[data.family_of(a)] + "55" for a in trans["from"]],
              hovertemplate="%{source.label} → %{target.label}: %{value:,} times<extra></extra>")))
fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=10))
st.plotly_chart(fig, width="stretch")
st.caption("Most frequent action transitions (A then B) in this cuisine. Left = earlier action, right = next action.")
