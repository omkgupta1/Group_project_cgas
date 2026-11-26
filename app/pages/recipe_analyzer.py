"""Recipe Analyzer: paste a recipe -> highlighted actions, flow, family profile, complexity, similar recipes."""

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from rapidfuzz.distance import Levenshtein

import app_data as data
import style
from cookproc.complexity import complexity_components, score_cpci
from cookproc.fingerprint import analysis_sequence, family_profile, fingerprint_new_recipe
from cookproc.plotting import FAMILY_COLORS, FAMILY_ORDER
from cookproc.preprocess import prepare_step

# Example recipes for the "Try an example" buttons (any recipe text works, these are just quick starts)
EXAMPLES = {
    "Onion-tomato curry": """Heat oil in a large pan over medium heat.
Chop the onions and fry them until golden.
Add ginger, garlic and the spices, and stir for a minute.
Add tomatoes and simmer for 10 minutes, stirring occasionally.
Garnish with coriander and serve hot.""",
    "Pancakes": """Whisk the flour, sugar, baking powder and salt in a bowl.
Beat the eggs with the milk and melted butter.
Pour the wet mixture into the dry ingredients and stir until just combined.
Heat a greased pan and pour in a ladle of batter.
Cook until bubbles form, then flip and cook the other side.
Serve warm with maple syrup.""",
    "Roast chicken": """Preheat the oven to 200C.
Rub the chicken with butter, garlic and herbs, and season with salt and pepper.
Stuff the cavity with lemon and thyme.
Roast for 1 hour 20 minutes, basting halfway through.
Rest for 15 minutes, then carve and serve.""",
    "Chocolate cake": """Preheat the oven and grease two cake tins.
Melt the chocolate and butter together.
Beat the eggs and sugar until pale, then fold in the chocolate.
Sift in the flour and fold gently.
Pour into the tins and bake for 25 minutes.
Cool, then spread the ganache over the top and decorate with berries.""",
    "Greek salad": """Chop the tomatoes, cucumber and peppers.
Slice the red onion thinly.
Toss the vegetables with olives and olive oil.
Crumble feta over the top, sprinkle with oregano and serve.""",
}


def load_example(name: str) -> None:
    """Button callback: put an example recipe into the text box."""
    st.session_state["recipe_text"] = EXAMPLES[name]


if "recipe_text" not in st.session_state:
    st.session_state["recipe_text"] = EXAMPLES["Onion-tomato curry"]

style.hero()

# ------------------------------------------------------------------ "Try your recipe now" card
with st.container(border=True, key="try-box"):
    style.try_header()
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Quick examples:")
        for name in EXAMPLES:
            st.button(name, on_click=load_example, args=(name,), key=f"ex_{name}", icon=":material/restaurant:")
    # A form, so the recipe is only analysed when the button is pressed
    with st.form("recipe_form", border=False):
        text = st.text_area("Instructions (one step per line)", key="recipe_text", height=190,
                            placeholder="e.g. Boil the pasta. Fry the garlic in olive oil. Toss and serve.")
        st.form_submit_button("Analyse recipe", type="primary", icon=":material/skillet:")

steps = [line.strip() for line in text.splitlines() if line.strip()]
if not steps:
    st.info("Paste some instructions above and press Analyse recipe.")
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
n_marked = 0
for s_idx, step in enumerate(steps):
    parts = []
    for c_idx, chunk in enumerate(prepare_step(step)):
        out, last = "", 0
        for d in sorted(by_chunk.get((s_idx, c_idx), []), key=lambda d: d["start_char"]):
            color = FAMILY_COLORS[d["family"]]
            word = (f"{html.escape(chunk[d['start_char']:d['end_char']])}"
                    f"<sub style='color:{color};font-weight:700'> {d['action']}</sub>")
            out += html.escape(chunk[last:d["start_char"]])
            out += style.highlight(word, color, delay=min(n_marked, 30) * 0.08)   # highlights sweep in one by one
            n_marked += 1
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
    m2.metric("Percentile", f"{min(percentile, 100)}%", help="More complex than this share of Food.com recipes")
    style.meter(score["cpci"])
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
