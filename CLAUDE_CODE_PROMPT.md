# Claude Code Prompt: Cooking Process Mining Project

> **How to use:** Create an empty project folder, put `PROJECT_PROPOSAL.md` in it, open Claude Code in that folder, and paste everything below the line as your first message.

---

You are helping me build my course project **"Computational Discovery of Cooking Techniques and Recipe Preparation Patterns"**. The full proposal is in `PROJECT_PROPOSAL.md` in this folder. Read it fully before doing anything.

I am Om Kumar Gupta (Roll No. 2023362), B.Tech CSE at IIIT Delhi. This is an academic project, so the code must be clean, reproducible, well commented, and every result must be backed by a script or notebook that I can re-run and explain in my viva.

## 0. Ground rules for how you work

1. **Work in phases** (listed in Section 4). At the end of each phase, stop, show me a short summary (what was built, key numbers, sample outputs, any problems) and wait for my "go" before starting the next phase.
2. **Start small.** Develop and debug every step on a sample of 2,000–5,000 recipes first. Only run on the full data after I approve.
3. **Never invent data or results.** If a number goes in the report, it must come from code you ran. If something fails, tell me honestly.
4. **Ask me before** downloading anything larger than 500 MB, installing heavy packages (torch, transformers), or doing anything that needs my credentials (Kaggle API key etc.).
5. Create a `CLAUDE.md` at the repo root with a short summary of the project, the folder layout, how to run each phase, and the conventions below, so future sessions keep context. Update it as the project grows.
6. Use git. Make one commit per finished step with a clear message. Add `data/raw/`, `data/interim/`, large `data/processed/` files, `.venv/` and model files to `.gitignore`.
7. Write simple, readable Python. Type hints and docstrings on all public functions. No giant notebooks with hidden state: logic lives in `src/`, notebooks only call it and show results.
8. Fix random seeds (`42`) everywhere so results are reproducible.

## 1. Environment setup

- Python 3.10 or newer. Create a virtual environment in `.venv`.
- Create `requirements.txt` with (pin versions after install):

```
pandas
numpy
pyarrow
pyyaml
tqdm
spacy
scikit-learn
scipy
statsmodels
scikit-posthocs
prefixspan
networkx
rapidfuzz
umap-learn
plotly
matplotlib
seaborn
streamlit
pytest
jupyter
```

- Download the spaCy model: `python -m spacy download en_core_web_sm`. Later, compare with `en_core_web_trf` on the gold set if time allows (ask me first, it is heavy).
- Optional (ask first): `gensim` for action embeddings; `transformers`, `datasets`, `torch` for the NER baseline; `kaggle` CLI for downloads.

## 2. Repository structure

```
cooking-process-mining/
├── CLAUDE.md
├── README.md
├── PROJECT_PROPOSAL.md
├── requirements.txt
├── .gitignore
├── config.yaml                 # paths, sample sizes, thresholds, seeds
├── data/
│   ├── raw/                    # original downloads (never edited)
│   ├── interim/                # cleaned, unified recipes
│   └── processed/              # action sequences, fingerprints, results (parquet)
├── resources/
│   ├── cooking_actions.yaml    # lexicon: canonical action -> synonyms, phrases, family
│   └── cuisine_map.yaml        # tag/region -> unified cuisine label
├── src/cookproc/
│   ├── __init__.py
│   ├── data_loading.py         # one loader per dataset -> unified schema
│   ├── preprocess.py           # cleaning, sentence + clause splitting
│   ├── extract_actions.py      # Deliverable 1
│   ├── fingerprint.py          # Deliverable 2 (representations)
│   ├── patterns.py             # Deliverable 2 (PrefixSpan/BIDE, clustering)
│   ├── cuisine_analysis.py     # Deliverable 3
│   ├── complexity.py           # Deliverable 4
│   └── utils.py
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_extract_actions.py
│   ├── 03_build_fingerprints.py
│   ├── 04_cuisine_analysis.py
│   ├── 05_complexity.py
│   └── run_all.py
├── eval/
│   ├── gold_annotations.jsonl  # hand-labelled action sequences
│   ├── annotate.py             # small CLI helper to label recipes quickly
│   └── evaluate_extraction.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_extraction_eval.ipynb
│   ├── 03_patterns.ipynb
│   ├── 04_cuisines.ipynb
│   └── 05_complexity.ipynb
├── app/
│   └── streamlit_app.py        # Deliverable 5 (+ pages/)
├── tests/
└── reports/
    ├── figures/
    └── final_report.md
```

## 3. Data

### 3.1 Dataset: Food.com Recipes and Interactions (Kaggle)

This is the **only main dataset** for the project. (Source paper: Majumder et al., EMNLP 2019.)

- Kaggle page: "Food.com Recipes and User Interactions" (slug `shuyangli94/food-com-recipes-and-user-interactions`).
- Files we need: **`RAW_recipes.csv`** and **`RAW_interactions.csv`**. The other files in the download (`PP_*`, `interactions_train/validation/test`, `ingr_map.pkl`) are tokenized versions for recommender models and are not needed.
- Download options:
  - With the Kaggle CLI: `kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data/raw --unzip` (needs my `~/.kaggle/kaggle.json` API token — ask me first, never ask me to paste the key into chat).
  - Or I download the zip by hand from the Kaggle website and put the two CSVs in `data/raw/`. Check which one I prefer.

**`RAW_recipes.csv` columns:** `name, id, minutes, contributor_id, submitted, tags, nutrition, n_steps, steps, description, ingredients, n_ingredients`.
- `steps`, `tags`, `ingredients` and `nutrition` are stored as **strings that look like Python lists** — parse them with `ast.literal_eval` (not `eval`).
- `nutrition` order: `[calories, total_fat_PDV, sugar_PDV, sodium_PDV, protein_PDV, saturated_fat_PDV, carbohydrates_PDV]`.
- The `steps` text is **already lowercased** in this dataset. This matters for spaCy (see Phase 2) — verify it on the data and tell me.

**`RAW_interactions.csv` columns:** `user_id, recipe_id, date, rating, review`.
- `rating` 0 usually means "review without a rating" — treat 0 as missing before averaging.
- Aggregate to `rating_mean` and `rating_count` per recipe.

Optional small corpora for extra evaluation only (ask me before downloading): **TASTEset** (recipes annotated with PROCESS entities) and the **English Recipe Flow Graph corpus** (300 recipes, Yamakata et al., LREC 2020).

### 3.2 What to do

1. Get the two CSVs into `data/raw/` (see above). Print row counts and column types for both and show me.
2. Write `data_loading.py` that produces one clean table with this schema:

```
recipe_id: int
title: str
steps: list[str]            # ordered instruction steps
n_steps: int
tags: list[str]
cuisine: str | None         # from cuisine_map.yaml, None if no/ambiguous cuisine tag
course: str | None          # from tags (main-dish, desserts, appetizers, breakfast, ...)
total_minutes: float | None
n_ingredients: int
ingredients: list[str]
calories: float | None      # first element of nutrition
rating_mean: float | None   # from RAW_interactions, ratings of 0 excluded
rating_count: int
submitted: date
```

3. **Cuisine mapping:** cuisine is inside the `tags` list (e.g. `italian`, `mexican`, `indian`, `chinese`, `thai`, `greek`, `french`, `japanese`, `middle-eastern` ...). First print the full tag vocabulary with counts and show me the candidate cuisine tags. Then build `resources/cuisine_map.yaml` (tag → unified cuisine label) together with me. Rules:
   - Ignore broad region tags (`north-american`, `european`, `asian`, `american`) when a more specific cuisine tag exists. Decide with me whether broad tags are used at all.
   - If a recipe has 2+ different specific cuisine tags, set `cuisine = None` for Deliverable 3 (keep the recipe for D1, D2, D4).
   - Do the same for `course` with a `course_map` section in the YAML.
4. **Cleaning:**
   - Drop recipes with missing/empty `steps` or fewer than 2 steps.
   - `minutes` has extreme outliers (some recipes list absurd times). Set `total_minutes = None` above a sensible cap (e.g. 3 days = 4320) and below 1; report how many were affected.
   - Remove exact duplicates (same title + same steps).
   - Normalize whitespace and unicode; remove empty steps inside the list.
5. Only keep cuisines with **≥ 200 recipes** for Deliverable 3 (threshold in `config.yaml`). Report the count per cuisine and the share of recipes with no cuisine tag.
6. Save as `data/interim/recipes.parquet`.
7. EDA notebook: recipes per cuisine, steps per recipe, words per step, minutes distribution, ratings distribution, missing values, recipes per year.

## 4. Phases

### Phase 1 — Data preparation and EDA
Everything in Section 3. **Checkpoint:** show me dataset counts, cuisine table, and 5 random cleaned recipes.

### Phase 2 — Deliverable 1: Cooking Action Extraction

**2a. Action lexicon (`resources/cooking_actions.yaml`)**
- Seed list of ~150 canonical cooking actions with synonyms and multi-word phrases, each mapped to one **technique family**:
  - `PREP`: chop, dice, mince, slice, cut, peel, grate, shred, crush, grind, mash, julienne, trim, core, pit, halve, quarter
  - `COMBINE`: add, mix, stir, whisk, beat, fold, combine, toss, knead, blend, puree, season
  - `HEAT_DRY`: bake, roast, grill, broil, toast, barbecue, char, sear (decide and document)
  - `HEAT_WET`: boil, simmer, steam, poach, blanch, braise, stew, pressure-cook, parboil, reduce
  - `HEAT_FAT`: fry, saute, deep-fry, shallow-fry, stir-fry, pan-fry, temper (tadka), brown, caramelize
  - `COLD_REST`: marinate, chill, refrigerate, freeze, soak, rest, set aside, cool, ferment, proof
  - `FINISH`: garnish, sprinkle, drizzle, serve, plate, top, dust, glaze
  - `SETUP`: preheat, grease, line, heat (pan/oil) — keep but allow excluding from analysis
- Phrase rules, e.g. "bring to a boil" → BOIL, "set aside" → REST, "deep fry" → DEEP_FRY, "heat oil" → HEAT, "pressure cook" → PRESSURE_COOK, "cut into" → CUT.
- **Expand the lexicon from data:** run the verb extractor over a large Food.com sample (e.g. 50K recipes), list the top ~500 verb lemmas by frequency (and also the top first-words of clauses, since imperative verbs often sit there), show them to me, and we decide together which ones are cooking actions.
- Explicit stoplist of non-cooking verbs: be, have, make (ambiguous — handle by context), use, let, need, keep, try, enjoy, etc.

**2b. Extraction pipeline (`extract_actions.py`)**
- Use `nlp.pipe(..., batch_size=..., n_process=...)` with NER disabled for speed.
- Steps:
  1. Split each instruction step into sentences.
  2. Split sentences into clauses on coordinated verbs (`conj` dependencies attached to the root verb) — "Chop the onions and fry them" → [chop, fry].
  3. For each clause find the action verb. **Food.com steps are lowercased and often have little punctuation** (one step can contain several sentences joined loosely), which makes sentence splitting and tagging harder. Test whether restoring a capital letter at the start of each step/sentence helps tagging, and also split on `;` and `, then`. **Known spaCy issue:** imperative recipe sentences ("Chop the onions") often get the first verb tagged as a noun/proper noun. Handle it with: (a) a rule that if the first token's lemma (lowercased) is in the lexicon, treat it as the action; (b) an imperative check — token is `VB`, is root or `conj`, and has no `nsubj` child; (c) a fallback trick of lowercasing the first word or prefixing "You " before parsing; compare these on the gold set and keep the best.
  4. Match multi-word phrases first (spaCy `PhraseMatcher` / `Matcher`), then single verbs.
  5. Map to canonical action + family. Keep the original span, step index and position in the recipe.
- Output per recipe: ordered list of actions, e.g. `["CHOP", "FRY", "ADD", "SIMMER"]`, plus a detailed table (`recipe_id, step_idx, clause_idx, verb_text, action, family, char_span`).
- Option to merge consecutive duplicates (`STIR → STIR → STIR` → `STIR`) — keep both raw and collapsed versions.
- The README example must work exactly:
  `"Chop the onions and fry them in oil. Add tomatoes and simmer for 10 minutes."` → `CHOP → FRY → ADD → SIMMER`.

**2c. Gold standard and evaluation**
- Build `eval/annotate.py`: a small CLI that shows a recipe and the predicted sequence, lets me accept or correct it, and appends to `gold_annotations.jsonl`. Sample 150–200 Food.com recipes stratified by cuisine (include some with no cuisine tag) and by number of steps. The sample must be drawn with a fixed seed and saved, and these recipes must not be used when tuning the lexicon rules (keep a separate small dev set of ~50 recipes for tuning).
- `evaluate_extraction.py`: action-level precision / recall / F1 (multiset match), family-level F1, normalized Levenshtein distance between predicted and gold sequences (use `rapidfuzz` on token sequences), per-action error table.
- Compare at least: (1) lexicon-only first-word baseline, (2) spaCy dependency pipeline, (3) spaCy + rules. Optional (ask first): (4) BERT token classifier fine-tuned on TASTEset `PROCESS` entities; (5) evaluate on the English Recipe Flow Graph corpus.

**Checkpoint:** show F1 table, 10 example extractions (good and bad), and the top error types.

### Phase 3 — Deliverable 2: Preparation Fingerprint and Patterns

**Fingerprint (`fingerprint.py`)** — for every recipe compute and save:
- Bag-of-actions vector (counts → TF-IDF).
- Family profile (proportion of each technique family, 8 values).
- Action bigrams and trigrams (ordered) → sparse vector.
- First-order transition matrix (flattened, normalized).
- Position features: for each family, its mean relative position (0 = start, 1 = end).
- Optional: action embeddings with word2vec over action sequences (ask before installing gensim); recipe vector = mean of action vectors.
- Save as `data/processed/fingerprints.parquet` (+ sparse matrices as `.npz`).

**Patterns (`patterns.py`)**
- Frequent sequential patterns with `prefixspan` (PrefixSpan, plus BIDE for closed patterns) on collapsed sequences; min support configurable (start 1–2%), max length 5–6. Use the callback/top-k options for memory.
- Clustering of fingerprints (k-means with k chosen by silhouette over k = 4..15; also try HDBSCAN from scikit-learn). Name each cluster as a "process archetype" from its top actions and top patterns.
- 2-D UMAP projection for visualisation.
- Process similarity: cosine on fingerprints + normalized edit distance on sequences; function `most_similar(recipe_id, k)`.

**Checkpoint:** top 30 patterns, cluster archetypes with example recipes, UMAP plot.

### Phase 4 — Deliverable 3: Cross-Cuisine Technique Analysis

In `cuisine_analysis.py`:
- Action and family frequency per cuisine (per-recipe normalized), with bootstrap 95% confidence intervals.
- **Characteristic techniques:** weighted log-odds ratio with informative Dirichlet prior (Monroe et al., 2008) — each cuisine vs all others; report z-scores; top 10 per cuisine.
- **Characteristic sequences:** for each cuisine, patterns with high support inside and high lift vs the rest (support_in / support_out), minimum support threshold.
- Cuisine-level transition matrices; Jensen–Shannon divergence between every pair of cuisines; hierarchical clustering → dendrogram; heatmap of cuisine × action (row-normalized).
- **Cuisine classification from process only:** logistic regression (and optionally gradient boosting) on fingerprints, stratified 5-fold CV, macro-F1 vs majority-class baseline, confusion matrix, top coefficients per cuisine. Balance classes by downsampling or class weights.
- Food.com is dominated by American recipes. Report results both with and without the largest cuisine(s), and use equal-size random samples per cuisine (repeat with several seeds) for any comparison that is sensitive to sample size.
- Produce result tables (CSV) and figures (PNG + Plotly HTML) in `reports/figures/`.

**Checkpoint:** top characteristic techniques/sequences per cuisine, JS dendrogram, classification results.

### Phase 5 — Deliverable 4: Cooking Process Complexity

In `complexity.py`, compute per recipe:
- `n_actions` (collapsed sequence length)
- `n_unique_actions`
- `action_entropy` (Shannon entropy of action distribution)
- `n_families` used
- `n_heat_stages` (count of separate heating episodes: a maximal run of HEAT_* actions = 1 stage, so ROAST → GRIND → FRY → SIMMER has 2–3 stages; document the rule)
- `n_family_switches` (how often the family changes along the sequence)
- `n_unique_bigrams`

**Cooking Process Complexity Index (CPCI):**
- Main version: mean of z-scored components (clip outliers at 1st/99th percentile). Rescale to 0–100.
- Check version: first principal component of the standardized components. Report loadings and Spearman correlation between the two versions.
- Report correlation matrix among components (drop or merge any pair with |r| > 0.9 and explain).

**Analysis:**
- CPCI distribution overall and by cuisine (violin/box plots); Kruskal–Wallis test + Dunn post-hoc with Holm correction.
- Spearman correlation of CPCI with `total_minutes`, `n_steps`, `rating_mean` (only recipes with ≥ 5 ratings), and with `n_ingredients` — the last one is to show that process complexity is a **different** signal from ingredient-based complexity.
- CPCI by course and diet where available.
- Show the 5 simplest and 5 most complex recipes per cuisine as sanity check.

**Checkpoint:** CPCI definition table, correlation table, cuisine comparison plot.

### Phase 6 — Deliverable 5: Interactive Cooking Technique Explorer

Streamlit app in `app/streamlit_app.py` with multiple pages. Load only precomputed parquet files (use `st.cache_data`) so it is fast. Plotly for all charts.

Pages:
1. **Recipe Analyzer** — text box to paste a recipe → shows highlighted action verbs in the text, the action sequence as a flow (CHOP → FRY → ...), family profile bar chart, CPCI score with percentile, and the 5 most process-similar recipes from the dataset.
2. **Cuisine Explorer** — pick a cuisine → top characteristic techniques (log-odds z-scores), top characteristic sequences, family profile vs global average, technique-flow Sankey diagram built from the transition matrix (top transitions only).
3. **Compare Cuisines** — pick 2–4 cuisines → side-by-side technique distributions, cuisine × action heatmap, JS-divergence dendrogram.
4. **Pattern Explorer** — table of frequent sequences with filters (cuisine, min support, length), click a pattern to see example recipes.
5. **Compare Recipes** — search two recipes by title → aligned sequences, similarity scores.
6. **Complexity** — CPCI distribution by cuisine/course, scatter of CPCI vs total time, component breakdown for a chosen recipe.
7. **About** — project summary, datasets, methods, extraction accuracy.

Run with `streamlit run app/streamlit_app.py`. Keep the app's data folder small enough (sample if needed) so it can be deployed later. Use a clean, consistent colour scheme with one fixed colour per technique family across all pages.

**Checkpoint:** screenshots/description of each page, list of any known bugs.

### Phase 7 — Testing, report, and packaging

- `pytest` tests: lexicon loading, the README extraction example, clause splitting, phrase matching ("bring to a boil"), fingerprint shapes, CPCI on toy sequences (Recipe A `CHOP → FRY → SERVE` must score lower than Recipe B `MARINATE → ROAST → GRIND → FRY → SIMMER → GARNISH`).
- `scripts/run_all.py` reproduces every result from raw data with one command (with a `--sample` flag).
- `reports/final_report.md`: introduction, related work (cite references in the proposal), data, methods for each deliverable, results with figures and tables, limitations, conclusion. Every number must come from the saved results files.
- `README.md`: setup, data download steps, how to run each phase, how to start the app, folder layout.

## 5. Known challenges — handle these deliberately

- **Imperative verbs mis-tagged** by spaCy (first word tagged as NOUN/PROPN). Covered in Phase 2.
- **Ambiguous words:** "heat" (setup vs cooking), "cook" (generic), "make", "cut" (prep), "brown" (verb vs colour), "season", "top" (verb vs noun), "dust". Use POS + dependency + lexicon context; log ambiguous cases.
- **Implicit actions** ("Pour into a greased pan" implies GREASE earlier) — do not invent actions, just extract what is written; mention in limitations.
- **Non-action instructions** ("Enjoy!", "Note: ...", "This recipe serves 4") — filter out.
- **Cuisine-specific techniques:** tempering/tadka, pressure-cook, stir-fry, braise, flambé etc. — make sure they are in the lexicon so non-American cuisines are not under-counted. Check the lexicon coverage per cuisine (share of clauses with no recognised action) and fix gaps.
- **Cuisine labels come from user tags:** many recipes have no cuisine tag and tags can be noisy. Never guess a cuisine; only use explicit tags.
- **Cuisine imbalance:** use per-recipe normalization, minimum counts, class weights, and bootstrap CIs.
- **Lowercased text** in Food.com steps (see Phase 2b).
- **Ratings are skewed** (most are 4–5), so treat them as weak signal and use only recipes with ≥ 5 ratings.
- **Scale:** spaCy on 100K+ recipes is slow — use `nlp.pipe` with multiprocessing, cache parsed results to parquet, and process in chunks with progress bars.

## 6. Final deliverables checklist

- [ ] Clean unified dataset + EDA notebook
- [ ] Action lexicon (YAML) + extraction pipeline + gold set + evaluation table (D1)
- [ ] Fingerprints, frequent patterns, process archetypes (D2)
- [ ] Cross-cuisine technique analysis with statistics and figures (D3)
- [ ] CPCI definition, analysis and figures (D4)
- [ ] Streamlit explorer with all pages working (D5)
- [ ] Tests passing, `run_all.py` working, README, CLAUDE.md
- [ ] `reports/final_report.md` with all figures

Start now with: read `PROJECT_PROPOSAL.md`, set up the environment and repo structure, create `CLAUDE.md`, then ask me for the dataset files and begin Phase 1.
