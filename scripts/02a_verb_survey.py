"""Phase 2a: find which verbs Food.com recipes actually use, to grow the action lexicon from data.

Counts, over a random sample of recipes:
  - verb_lemma : lemma of every token spaCy tags as VERB
  - first_word : first word of every chunk (imperative verbs usually sit here,
                 even when spaCy wrongly tags them as nouns)

Output: reports/verb_survey.csv  (word, n_as_verb, n_as_first_word, in_lexicon)

Run:  python scripts/02a_verb_survey.py
"""

from collections import Counter

import pandas as pd
import spacy
from tqdm import tqdm

from cookproc.preprocess import prepare_step
from cookproc.utils import load_config, project_path

SURVEY_SIZE = 20000


def main() -> None:
    config = load_config()
    recipes = pd.read_parquet(project_path(config["paths"]["recipes_clean"]), columns=["recipe_id", "steps"])
    sample = recipes.sample(SURVEY_SIZE, random_state=config["seed"])

    chunks = [chunk for steps in sample["steps"] for step in steps for chunk in prepare_step(step)]
    print(f"{len(sample)} recipes -> {len(chunks)} chunks")

    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    verb_counts = Counter()
    first_word_counts = Counter()
    for doc in tqdm(nlp.pipe(chunks, batch_size=1000, n_process=6), total=len(chunks)):
        for token in doc:
            if token.pos_ == "VERB":
                verb_counts[token.lemma_.lower()] += 1
        words = [t for t in doc if t.is_alpha]
        if words:
            first_word_counts[words[0].lower_] += 1

    # Is the word already covered by the lexicon? (lexicon may not exist on the very first run)
    try:
        from cookproc.extract_actions import load_lexicon
        known = set(load_lexicon(project_path(config["paths"]["action_lexicon"]))["word_to_action"])
    except (FileNotFoundError, ImportError):
        known = set()

    words = set(verb_counts) | set(first_word_counts)
    table = pd.DataFrame({
        "word": sorted(words),
    })
    table["n_as_verb"] = table["word"].map(verb_counts).fillna(0).astype(int)
    table["n_as_first_word"] = table["word"].map(first_word_counts).fillna(0).astype(int)
    table["in_lexicon"] = table["word"].isin(known)
    table["total"] = table["n_as_verb"] + table["n_as_first_word"]
    table = table.sort_values("total", ascending=False).head(500)
    table.to_csv(project_path("reports/verb_survey.csv"), index=False)
    print(table.head(60).to_string(index=False))


# The guard is required: spaCy's n_process starts new Python processes that re-import this file.
if __name__ == "__main__":
    main()
