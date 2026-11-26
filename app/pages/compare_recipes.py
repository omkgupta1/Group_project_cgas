"""Compare Recipes: two recipes side by side with aligned action sequences and process similarity."""

from difflib import SequenceMatcher

import pandas as pd
import streamlit as st
from rapidfuzz.distance import Levenshtein

import app_data as data
import style

style.page_header("Preparation fingerprints", "Compare Recipes",
                  "Pick two recipes and see how similar their cooking processes are, action by action.")
recipes = data.recipes()
X = data.fingerprints()


def pick(label: str, default_query: str, key: str) -> int:
    """Search box + selectbox; returns the row position of the chosen recipe."""
    query = st.text_input(f"Search {label}", default_query, key=f"q_{key}")
    hits = recipes[recipes["title"].str.contains(query, case=False, na=False, regex=False)].head(50)
    if hits.empty:
        st.warning("No recipe title contains that text.")
        st.stop()
    options = {f"{r.title}  [{r.cuisine or '—'}]": i for i, r in zip(hits.index, hits.itertuples())}
    return options[st.selectbox(label, list(options), key=f"s_{key}")]


col1, col2 = st.columns(2)
with col1:
    a = pick("Recipe A", "curry", "a")
with col2:
    b = pick("Recipe B", "lasagna", "b")
ra, rb = recipes.loc[a], recipes.loc[b]
pos_a, pos_b = recipes.index.get_loc(a), recipes.index.get_loc(b)

# ------------------------------------------------------------------ similarity scores
cosine = float(X[pos_a] @ X[pos_b])
edit = Levenshtein.normalized_distance(ra["seq"], rb["seq"])
jaccard = len(set(ra["seq"]) & set(rb["seq"])) / len(set(ra["seq"]) | set(rb["seq"]))
m1, m2, m3 = st.columns(3)
m1.metric("Fingerprint cosine", f"{cosine:.2f}", help="1 = same process profile")
m2.metric("Sequence edit distance", f"{edit:.2f}", help="0 = identical order of actions, 1 = nothing in common")
m3.metric("Shared actions (Jaccard)", f"{jaccard:.0%}")

# ------------------------------------------------------------------ sequences
col1, col2 = st.columns(2)
for col, r in [(col1, ra), (col2, rb)]:
    with col:
        st.markdown(f"**{r['title']}** · {r['cuisine'] or 'no cuisine'} · CPCI {r['cpci']:.0f}")
        st.markdown(data.flow_html(r["seq"]), unsafe_allow_html=True)

# ------------------------------------------------------------------ alignment
st.subheader("Aligned sequences")
rows = []
matcher = SequenceMatcher(a=ra["seq"], b=rb["seq"], autojunk=False)
for op, i1, i2, j1, j2 in matcher.get_opcodes():
    left, right = ra["seq"][i1:i2], rb["seq"][j1:j2]
    for k in range(max(len(left), len(right))):
        rows.append({"Recipe A": left[k] if k < len(left) else "",
                     "Recipe B": right[k] if k < len(right) else "",
                     "": {"equal": "same", "replace": "different", "delete": "only A", "insert": "only B"}[op]})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("Alignment of the two action sequences (longest matching blocks, Python difflib).")

with st.expander("Show instructions"):
    c1, c2 = st.columns(2)
    for col, r in [(c1, ra), (c2, rb)]:
        with col:
            for i, step in enumerate(r["steps"], start=1):
                st.write(f"{i}. {step}")
