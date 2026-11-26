"""About: project summary, data, methods and extraction accuracy."""

import streamlit as st

import app_data as data
import style

style.page_header("About this project", "Computational Discovery of Cooking Techniques",
                  "Om Kumar Gupta (2023362) and Divyansh Singh (2023207), B.Tech, IIIT Delhi.")

st.markdown("""
Most recipe analysis looks at *ingredients*. This project looks at the *process*: which cooking actions a recipe
asks for, and in which order. Every recipe is turned into an action sequence such as
`CHOP → FRY → ADD → SIMMER`, and everything in this app is computed from those sequences.
""")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Recipes analysed", "229,189")
c2.metric("Cuisines", "29")
c3.metric("Canonical actions", "129")
c4.metric("Technique families", "10")

st.subheader("How it works")
style.pipeline([
    ("Recipe text", "Food.com instructions, cleaned and split into steps."),
    ("Action extraction", "spaCy dependency parse + rules + a lexicon of 129 actions."),
    ("Fingerprint", "TF-IDF of actions, family profile, transitions, n-grams."),
    ("Patterns & cuisines", "PrefixSpan patterns, archetypes, log-odds, JS distance."),
    ("Complexity", "CPCI from length, entropy, family diversity and heat stages."),
])

st.markdown("""
**Data.** Food.com Recipes and Interactions (Majumder et al., EMNLP 2019, Kaggle): 231,637 recipes, of which
229,189 remain after cleaning. Cuisine comes only from explicit user tags (31% of recipes have one).
This app uses a sample (up to 600 recipes per cuisine + 15,000 others) so it stays small;
all statistics in the tables were computed on the full data.

**Methods.**
1. *Action extraction*: spaCy dependency parse + rules + a lexicon of 129 canonical actions in 10 technique families.
2. *Preparation fingerprint*: TF-IDF bag of actions, family profile, family transition matrix, action n-grams;
   frequent sequential patterns (PrefixSpan); k-means process archetypes.
3. *Cross-cuisine analysis*: weighted log-odds with an informative Dirichlet prior, lift of n-grams,
   Jensen-Shannon distance between transition distributions, process-only cuisine classification.
4. *Complexity*: Cooking Process Complexity Index (CPCI) from length, entropy, family diversity and heat stages.
""")

st.subheader("Extraction accuracy")
st.dataframe(data.table("extraction_eval"), hide_index=True, width="stretch")
st.caption("150 test recipes stratified by cuisine and length, 1,379 gold actions. "
           "Important: the gold labels were drafted by Claude following eval/ANNOTATION_GUIDELINES.md and still "
           "need human review (python eval/annotate.py --review); numbers may change after review.")

st.subheader("Technique families")
lex = data.lexicon()
st.markdown(data.family_legend_html(), unsafe_allow_html=True)
st.dataframe({"family": list(lex["families"]),
              "actions": [", ".join(a for a, f in lex["action_to_family"].items() if f == fam)
                          for fam in lex["families"]]}, hide_index=True, width="stretch")
