"""Lexicon coverage check: what do the chunks WITHOUT any extracted action start with?

If they mostly start with handling verbs (place, pour, remove ...) or are not instructions at all
("the cakes should be ..."), the lexicon has no important gaps. Output: reports/no_action_first_words.csv

Run:  python eval/no_action_chunks.py
"""

from collections import Counter

import pandas as pd

from cookproc.extract_actions import ActionExtractor
from cookproc.preprocess import prepare_step
from cookproc.utils import load_config, project_path

SAMPLE = 4000


def main() -> None:
    config = load_config()
    recipes = pd.read_parquet(project_path(config["paths"]["recipes_clean"]), columns=["recipe_id", "steps"])
    recipes = recipes.sample(SAMPLE, random_state=config["seed"])
    extractor = ActionExtractor(project_path(config["paths"]["action_lexicon"]))
    results = extractor.extract_many([list(s) for s in recipes["steps"]])

    first_words, examples, n_chunks = Counter(), {}, 0
    for steps, actions in zip(recipes["steps"], results):
        with_action = {(a["step_idx"], a["chunk_idx"]) for a in actions}
        for s_idx, step in enumerate(steps):
            for c_idx, chunk in enumerate(prepare_step(step)):
                n_chunks += 1
                words = [w for w in chunk.lower().split() if w.isalpha()]
                if (s_idx, c_idx) not in with_action and words:
                    first_words[words[0]] += 1
                    examples.setdefault(words[0], chunk[:80])

    total = sum(first_words.values())
    table = pd.DataFrame([{"first_word": w, "n_chunks": n, "share_of_no_action": n / total, "example": examples[w]}
                          for w, n in first_words.most_common(60)])
    table.to_csv(project_path("reports/no_action_first_words.csv"), index=False)
    print(f"{total} of {n_chunks} chunks ({total / n_chunks:.1%}) have no action. Most common first words:")
    print(table.head(25).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
