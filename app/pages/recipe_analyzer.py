"""Recipe Analyzer: paste a recipe -> highlighted actions, flow, family profile, complexity, similar recipes."""

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from rapidfuzz.distance import Levenshtein

import app_data as data
from cookproc.complexity import complexity_components, score_cpci
from cookproc.fingerprint import analysis_sequence, family_profile, fingerprint_new_recipe
from cookproc.plotting import FAMILY_COLORS, FAMILY_ORDER
from cookproc.preprocess import prepare_step

EXAMPLE = """Heat oil in a large pan over medium heat.
Chop the onions and fry them until golden.
Add ginger, garlic and the spices, and stir for a minute.
Add tomatoes and simmer for 10 minutes, stirring occasionally.
Garnish with coriander and serve hot."""

st.title("Recipe Analyzer")
st.caption("Paste recipe instructions (one step per line). The extractor finds the cooking actions, "
           "builds the preparation fingerprint and scores the process complexity.")

text = st.text_area("Instructions", EXAMPLE, height=170)
steps = [line.strip() for line in text.splitlines() if line.strip()]
if not steps:
    st.info("Type or paste some instructions above.")
    st.stop()

lex = data.lexicon()
details = data.extractor().extract_details(steps)
raw_sequence = [d["action"] for d in details]
sequence = analysis_sequence(raw_sequence, lex["action_to_family"], ["SETUP"])

# ------------------------------------------------------------------ highlighted text
st.subheader("Actions found in the text")
by_chunk = {}
for d in details:
    by_chunk.setdefault((d["step_idx"], d["chunk_idx"]), []).append(d)
lines = []
for s_idx, step in enumerate(steps):
    parts = []
    for c_idx, chunk in enumerate(prepare_step(step)):
        out, last = "", 0
        for d in sorted(by_chunk.get((s_idx, c_idx), []), key=lambda d: d["start_char"]):
            color = FAMILY_COLORS[d["family"]]
            out += html.escape(chunk[last:d["start_char"]])
            out += (f"<mark style='background:{color}33;border-bottom:2px solid {color};padding:0 2px'>"
                    f"{html.escape(chunk[d['start_char']:d['end_char']])}"
                    f"<sub style='color:{color};font-weight:700'> {d['action']}</sub></mark>")
            last = d["end_char"]
        parts.append(out + html.escape(chunk[last:]))
    lines.append(f"<li>{' '.join(parts)}</li>")
st.markdown(f"<ol style='line-height:1.9'>{''.join(lines)}</ol>", unsafe_allow_html=True)
st.markdown(data.family_legend_html(), unsafe_allow_html=True)

st.subheader("Action sequence")
st.markdown(data.flow_html(raw_sequence), unsafe_allow_html=True)
st.caption(f"{len(raw_sequence)} actions. For analysis, SETUP actions are removed and repeats merged: "
           f"{' → '.join(sequence) if sequence else '—'}")

if len(sequence) < 1:
    st.warning("No cooking techniques found, so no fingerprint or complexity score.")
    st.stop()

col1, col2 = st.columns([1, 1])

# ------------------------------------------------------------------ family profile
with col1:
    st.subheader("Technique-family profile")
    families = lex["families"]
    profile = family_profile([sequence], lex["action_to_family"], families)[0]
    shown = [f for f in FAMILY_ORDER if f != "SETUP"]
    values = [profile[families.index(f)] for f in shown]
    fig = go.Figure(go.Bar(x=values, y=shown, orientation="h", marker_color=[FAMILY_COLORS[f] for f in shown],
                           hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
    fig.update_layout(height=330, margin=dict(l=0, r=10, t=10, b=0), xaxis_tickformat=".0%",
                      yaxis_autorange="reversed", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ complexity
with col2:
    st.subheader("Cooking Process Complexity (CPCI)")
    params = data.json_file("complexity_params")
    comp = pd.DataFrame([complexity_components(sequence, lex["action_to_family"])])
    score = score_cpci(comp, params).iloc[0]
    percentile = int(np.searchsorted(params["cpci_percentiles"], score["cpci"]))
    m1, m2 = st.columns(2)
    m1.metric("CPCI (0-100)", f"{score['cpci']:.0f}")
    m2.metric("More complex than", f"{min(percentile, 100)}% of recipes")
    st.dataframe(comp[params["columns"]].T.rename(columns={0: "value"}), width="stretch")
    st.caption("CPCI = mean of standardized components, rescaled to 0-100 on the Food.com recipes.")

# ------------------------------------------------------------------ similar recipes
st.subheader("Most process-similar recipes")
vocab = data.json_file("fingerprint_vocab")
query = fingerprint_new_recipe(sequence, vocab["actions"], vocab["idf"], lex["action_to_family"], families)
X = data.fingerprints()
cosine = X @ query
best = np.argsort(-cosine)[:5]
rec = data.recipes()
rows = []
for i in best:
    r = rec.iloc[i]
    rows.append({"recipe": r["title"], "cuisine": r["cuisine"] or "—", "cosine": round(float(cosine[i]), 3),
                 "edit distance": round(Levenshtein.normalized_distance(sequence, r["seq"]), 3),
                 "sequence": " → ".join(r["seq"])})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
st.caption(f"Searched {len(rec):,} recipes in the app sample. Cosine similarity of combined fingerprints "
           "(1 = same process profile); edit distance compares the order (0 = identical sequence).")
