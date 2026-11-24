# Computational Discovery of Cooking Techniques and Recipe Preparation Patterns

**Om Kumar Gupta** (Roll No. 2023362), B.Tech Computer Science, IIIT Delhi
Area: Computational Gastronomy · Natural Language Processing · Data Mining

> Every number in this report was produced by the scripts in this repository and can be found in the CSV
> files in `reports/` (file names are given in brackets). Figures are in `reports/figures/`.

---

## Abstract

Recipe analysis usually studies ingredients. This project studies the cooking **process**. We built an NLP
pipeline that turns free-text instructions into ordered sequences of cooking actions (`CHOP → FRY → ADD → SIMMER`)
and ran it on 229,189 Food.com recipes, extracting 2.19 million actions. On 150 test recipes the final
rule-augmented spaCy extractor reaches an action-level F1 of **0.956**, against 0.675 for a first-word baseline
and 0.697 for plain spaCy (gold labels drafted by Claude, pending human review). From the sequences we build a
*preparation fingerprint* per recipe, mine frequent sequential patterns, and find five soft "process archetypes"
(mix-and-bake, stovetop cook-and-stir, assemble-and-bake, simmered, topped bakes). Across 29 cuisines, weighted
log-odds recover well-known signature techniques (stir-frying for Chinese and Thai, frying and grinding for Indian,
shredding and topping for Mexican, draining and tossing for Italian), and clustering cuisines by their action
transitions separates an Asian, a Mediterranean/Latin and a Northern-European/Anglo group. Technique alone
predicts cuisine only weakly (macro-F1 0.09–0.12 vs 0.03 chance). Finally, a Cooking Process Complexity Index
(CPCI) correlates with the number of steps (ρ = 0.76) and cooking time (ρ = 0.38), only moderately with ingredient
count (ρ = 0.45), and not at all with user rating (ρ ≈ 0).

---

## 1. Introduction and research questions

A recipe is a procedure as much as a list of ingredients. Two dishes with similar ingredients can be cooked very
differently, and cuisines are often described by their techniques: tempering in Indian cooking, stir-frying in
Chinese cooking, braising in French cooking. These differences are easy to describe in words but have rarely been
measured at scale, because the process information is hidden in free-text instructions.

Research questions (from the proposal):

1. How accurately can cooking actions be extracted from free-text recipe instructions?
2. What are the most common preparation patterns across recipes?
3. Which techniques and technique sequences are characteristic of each cuisine?
4. How complex are cooking processes, and how does complexity vary across recipes and cuisines?
5. How do techniques relate to recipe characteristics such as total time, number of steps, course and diet?

## 2. Related work

- **Food.com dataset** — Majumder et al. (2019) collected the recipes and reviews used here, for personalised
  recipe generation.
- **Recipe entity recognition** — TASTEset (Wróblewska et al., 2022) annotates recipes with entities including a
  cooking PROCESS type; the English Recipe Flow Graph corpus (Yamakata et al., 2020) annotates actions and their order.
- **Recipe interpretation** — Kiddon et al. (2015) learn, without supervision, how actions connect to ingredients.
- **Sequential pattern mining** — PrefixSpan (Pei et al., 2001).
- **Distinctive vocabulary** — weighted log-odds with an informative Dirichlet prior (Monroe et al., 2008).

Unlike ingredient-based work (Assignments 1–2, ingredient-based complexity indices), this project uses the
**ordered sequence of actions** as the unit of analysis.

## 3. Data

**Source.** Food.com Recipes and Interactions (Kaggle): `RAW_recipes.csv` (231,637 recipes) and
`RAW_interactions.csv` (1,132,367 reviews).

**Observations about the raw data** (`scripts/00_inspect_raw.py`)
- All 2,262,051 instruction steps are lowercase and punctuation is separated by spaces (`"drain , let cool , and cut"`).
  This matters for the NLP step.
- 60,847 reviews have rating 0, which means "review without a star rating"; these were treated as missing.
- 76.2% of all star ratings are 5 stars, so ratings are a weak signal.

**Cleaning** (`scripts/01_prepare_data.py`)

| Rule | Recipes affected |
|---|---|
| fewer than 2 steps → dropped | 2,443 |
| exact duplicate (same title + steps) → dropped | 5 |
| cooking time < 1 minute → set to missing | 1,094 |
| cooking time > 3 days (4,320 min) → set to missing | 467 |
| **clean recipes** | **229,189** |

**Cuisine labels.** Food.com has no cuisine field, so cuisine comes from user tags through
`resources/cuisine_map.yaml`. Decisions (made together with the author):
grouped labels (cajun, creole, midwestern → american; szechuan, cantonese → chinese; swedish, danish → scandinavian);
broad continent tags (north-american, asian, european) never used; when a recipe has a parent tag and a more
specific child (african + moroccan, american + tex-mex, central-american + caribbean) the **specific tag wins**;
two genuinely different cuisines (e.g. italian + mexican) give no label. The overrides follow the measured tag
hierarchy (for example 100% of moroccan recipes are also tagged african). Without the "specific wins" rule, 825 of
897 Moroccan recipes would have been lost.

Result: **29 cuisines with ≥ 200 recipes** (`reports/cuisine_counts.csv`); 69.1% of recipes have no cuisine label.
The data are dominated by American recipes (25,654), followed by Italian (6,479), Mexican (5,227),
Canadian (3,256) and Australian/NZ (2,786).

**Basic statistics** (`notebooks/01_eda.ipynb`): median 9 steps per recipe (max 145), median 9 words per step
(max 168), median cooking time 40 minutes. Most recipes were submitted between 2002 and 2009.

## 4. Deliverable 1 — Cooking action extraction

### 4.1 Lexicon

`resources/cooking_actions.yaml` defines **129 canonical actions** in **10 technique families**, reached through
187 single words, 24 fixed phrases and 32 "gapped" phrases. The 8 families of the proposal were extended with
`ASSEMBLE` (spread, layer, stuff, coat, roll …) and `HEAT_OTHER` (cook, microwave, melt, warm) because many frequent
actions fit none of the original families.

| Family | Examples |
|---|---|
| PREP | chop, dice, slice, peel, grate, grind, drain, strain |
| COMBINE | add, mix, stir, whisk, beat, fold, knead, season |
| ASSEMBLE | spread, layer, fill, stuff, roll, shape, coat, brush |
| HEAT_DRY | bake, roast, grill, broil, toast |
| HEAT_WET | boil, simmer, steam, poach, blanch, braise, reduce |
| HEAT_FAT | fry, sauté, deep-fry, stir-fry, sear, brown, temper |
| HEAT_OTHER | cook, microwave, melt, warm |
| COLD_REST | marinate, chill, refrigerate, soak, rest, cool, proof |
| FINISH | serve, garnish, sprinkle, drizzle, top |
| SETUP | preheat, heat, grease, line |

The lexicon was seeded from the brief and then **expanded from the data**: a verb survey of 20,000 recipes
(`reports/verb_survey.csv`) listed the 500 most frequent verb lemmas and clause-initial words, which were reviewed
one by one. Two deliberate decisions:

- **Handling verbs are not techniques.** Place, put, pour, transfer, remove, cover, flip and spoon say where food
  goes, not how it is cooked. Including them would make `PLACE → POUR` the most common pattern.
- **An ignore list** stops look-alikes: `brown sugar`, `cream cheese`, `baking soda`, `frying pan`, `reduce heat`.

### 4.2 Pipeline (`src/cookproc/extract_actions.py`)

1. Re-attach punctuation and split each step into chunks at `. ; ! ?` and at "then".
2. Parse the chunks with spaCy `en_core_web_sm` (`nlp.pipe`, 8 processes, NER disabled).
3. Match the ignore list, then fixed phrases (`deep fry` → DEEP_FRY), then gapped phrases
   (`bring the water to a boil` → BOIL, `let it cool` → COOL).
4. Accept a single word if one of three rules holds:
   - **A.** It starts a clause (start of chunk, or after `,` / `and` / `then`, skipping adverbs such as "gently").
     This fixes spaCy's known habit of tagging imperative verbs as nouns: in our data `brown`, `drain`, `season`,
     `top` and `simmer` at the start of a step are tagged NOUN/ADJ/PROPN.
   - **B.** spaCy tags it as an imperative verb (base form, ROOT or `conj`, no subject).
   - **C.** It is an accompanying gerund: "simmer, *stirring* occasionally" (but not "before *serving*").
5. Map the word to its canonical action and family. Keep the raw sequence and a collapsed one (repeats merged).

The README example gives exactly `CHOP → FRY → ADD → SIMMER` (tested in `tests/test_extract_actions.py`).

### 4.3 Evaluation

**Gold standard.** 150 test recipes, stratified by cuisine and length (for each of the 29 cuisines plus "no
cuisine": 2 short, 2 medium and 1 long recipe), drawn with seed 42 (`eval/gold_sample.json`). A separate dev set of
50 recipes was used for tuning the rules; **the test set was never used for tuning**. The gold sequences (1,379
actions, 9.2 per recipe) follow `eval/ANNOTATION_GUIDELINES.md`.

> **Caveat.** The gold labels were *drafted by Claude*, reading only the recipe text, before the extractor was run on
> them. The same assistant also wrote the rules, so the scores below are likely optimistic. They must be reviewed by
> a person (`python eval/annotate.py --review`) before being treated as final.

Metrics (`eval/evaluate_extraction.py`): multiset precision/recall/F1 of actions, F1 after mapping to families,
mean normalised Levenshtein distance between predicted and gold sequences (the only metric that checks order), and
the share of recipes whose sequence is exactly right.

| Method | Precision | Recall | F1 | Family F1 | Edit distance ↓ | Exact match |
|---|---|---|---|---|---|---|
| first word of each chunk (baseline) | 0.960 | 0.521 | 0.675 | 0.694 | 0.453 | 0.047 |
| spaCy dependency only | 0.957 | 0.548 | 0.697 | 0.715 | 0.446 | 0.060 |
| spaCy + rules, lowercase input | 0.968 | 0.944 | 0.956 | 0.959 | 0.082 | 0.507 |
| spaCy + rules, "You …" prefix trick | 0.969 | 0.943 | 0.956 | 0.959 | 0.083 | 0.507 |
| **spaCy + rules (final)** | **0.971** | **0.942** | **0.956** | **0.959** | **0.083** | **0.513** |

[`extraction_eval.csv`]

- Plain spaCy is barely better than the first-word baseline, because of the mis-tagged imperatives.
  The clause-start rule and the phrases are what raise recall from 0.55 to 0.94.
- Re-capitalising the text and the "You" prefix trick made no measurable difference.
- **Main remaining errors** (`extraction_per_action.csv`, `extraction_examples.md`):
  - paraphrased techniques: "remove the seeds" (gold SEED), "remove the crusts" (gold TRIM)
  - "fill a glass with ice" extracted as FILL, which is the largest false-positive source (6)
  - typos ("stirfry", "panfry", "mill well")
  - actions after a prepositional opening without a comma ("in a large bowl mix …")

**Lexicon coverage** (`lexicon_coverage_by_cuisine.csv`, `no_action_first_words.csv`):
- 24.0% of instruction chunks contain no recognised action.
- Most of them are handling or non-instructions by design. The most common first words are place (10.0%),
  pour (6.3%), remove (6.0%), put, cover and spoon, plus sentences like "the cakes should be…" and "you may wish…".
- Coverage is similar across cuisines: 20.0% of chunks without an action for Thai, up to 30.9% for Native American.
  Asian cuisines are among the *best* covered, so non-American cuisines are not under-counted.

### 4.4 Output on the full data

| | |
|---|---|
| recipes processed | 229,189 (about 11 minutes on 8 cores) |
| actions extracted | 2,188,772 (mean 9.6, median 9 per recipe) |
| recipes with no action | 448 |
| distinct actions used | 129 |

Family shares of all actions: COMBINE 39.3%, FINISH 9.3%, PREP 9.1%, COLD_REST 7.8%, ASSEMBLE 7.7%,
HEAT_OTHER 7.3%, SETUP 6.3%, HEAT_DRY 5.5%, HEAT_WET 4.8%, HEAT_FAT 3.0%.

For all later analysis, SETUP actions are removed (they say little about technique), repeated neighbours are merged,
and recipes with fewer than 2 actions are left out. That leaves **225,043 recipes**.

## 5. Deliverable 2 — Preparation fingerprint and patterns

### 5.1 Fingerprint (`src/cookproc/fingerprint.py`)

| Part | Size | Meaning |
|---|---|---|
| bag of actions (TF-IDF) | 125 | which actions; rare ones (TEMPER) weigh more than ADD |
| family profile | 10 | share of each family (sums to 1) |
| family transition matrix | 10×10 | first-order Markov chain over families |
| action bigrams + trigrams | 14,138 | ordered pairs/triples seen in ≥ 20 recipes (bigrams = action-level transitions) |
| family positions | 10 | mean relative position (0 = start, 1 = end) |

The **combined fingerprint** joins TF-IDF, family profile and family transitions, each scaled to unit length (235
dimensions), so each block weighs the same in cosine similarity.

### 5.2 Frequent patterns (PrefixSpan)

Mined on a fixed random sample of 50,000 recipes (support ≥ 2%, length 2–5): **927 frequent patterns**
[`patterns_frequent.csv`]. The closed-pattern filter returned the same 927 patterns (`patterns_closed.csv`): in
real data a pattern and its extension almost never have *exactly* the same support. 551 patterns consist of
all-different actions ("informative"); patterns like `ADD > ADD > ADD` are frequent but uninformative.

| Pattern (gaps allowed) | Support |
|---|---|
| ADD > STIR | 28.4% |
| ADD > SERVE | 22.4% |
| ADD > COOK | 22.2% |
| ADD > BAKE | 19.8% |
| ADD > MIX > BAKE | 7.0% |
| ADD > BAKE > COOL | 6.3% |
| ADD > COOK > STIR > SERVE | 5.3% |

### 5.3 Process archetypes

k-means on the combined fingerprint, k chosen by silhouette over k = 4…15 [`cluster_k_selection.csv`].
The best is **k = 5**, but silhouette is low everywhere (0.047–0.056). An HDBSCAN check on the 2-D UMAP map found
only 2 dense regions, which do not agree with k-means (adjusted Rand index −0.01) [`hdbscan_check.json`].

**Interpretation.** Cooking processes form a *continuum* with soft archetypes, not well-separated types. The
archetypes are still meaningful, as the most typical members show [`archetypes.csv`]:

| Archetype (top-lift actions) | Recipes | Mean actions | Main courses | Most typical recipes |
|---|---|---|---|---|
| Mix-and-bake (MIX / BAKE / COMBINE) | 65,868 (29%) | 7.9 | desserts 36%, breads 13% | oat cranberry cookies, zucchini banana bread |
| Stovetop cook-and-stir (COOK / STIR / ADD) | 46,897 (21%) | 10.2 | main 42%, sides 15% | butter chicken, stir-fried pork, chowder |
| Assemble-and-bake (CUT / BAKE / MIX) | 46,497 (21%) | 8.5 | main 29%, desserts 19% | meat pie, meatloaf, streusel bars, tart |
| Simmered (SIMMER / BOIL / SAUTÉ) | 34,318 (15%) | 10.0 | main 37%, soups 17% | tortilla soup, marinara, mushroom chili |
| Topped bakes (TOP / SPRINKLE / SERVE) | 31,463 (14%) | 6.5 | main 28%, desserts 14% | apple crisp, layered casseroles |

![UMAP of process archetypes](figures/umap_archetypes.png)

**Process similarity.** `patterns.most_similar()` returns the k recipes with the highest fingerprint cosine plus
their sequence edit distance (demonstrated in `notebooks/03_patterns.ipynb` and in the app).

## 6. Deliverable 3 — Cross-cuisine technique analysis

69,103 recipes in 29 cuisines. Because American recipes dominate, every size-sensitive comparison is repeated on
equal-size samples (200 recipes per cuisine, 5 seeds).

### 6.1 Family profiles

![Family profile per cuisine](figures/cuisine_family_profile.png)

Fat-based heat is most common in Chinese recipes (8.9% of actions, 95% CI 8.4–9.4%), then other South-East Asian
(7.4%), Indian (7.1%) and Thai (6.2%) [`cuisine_family_profile.csv`].

### 6.2 Characteristic techniques (weighted log-odds, informative Dirichlet prior)

| Cuisine | Top characteristic techniques (z-score) |
|---|---|
| Chinese | STIR_FRY (79.2), MARINATE (18.5), ADD (17.7) |
| Thai | STIR_FRY (37.1), ADD (16.2), TOSS (10.1) |
| Indian | FRY (37.4), ADD (37.1), GRIND (22.4) |
| Korean | MARINATE (12.1), GRILL (10.6), STIR_FRY (10.1) |
| Mexican | TOP (26.4), SHRED (20.9), WARM (12.7) |
| Tex-Mex | TOP (15.1), BROWN (10.9), MICROWAVE (7.5) |
| Italian | COOK (24.2), DRAIN (22.0), TOSS (21.1) |
| Greek | BRUSH (14.6), DRIZZLE (10.6), SQUEEZE (10.4) |
| Caribbean | MARINATE (12.7), GRILL (10.1), BLEND (7.1) |
| German | PROOF (12.1), KNEAD (10.3), BEAT (7.1) |
| Eastern European | PROOF (12.8), ROLL (11.0), KNEAD (10.7) |
| American | BAKE (44.0), COMBINE (28.5), BEAT (26.4) |

[`cuisine_top_techniques.csv`; all 29 cuisines in the CSV and `figures/cuisine_top_techniques.png`]

These match culinary knowledge:
- stir-frying in Chinese and Thai cooking
- frying and grinding spices in Indian cooking
- marinating and grilling in Korean and Caribbean cooking
- tortillas (warm, shred, top) in Mexican cooking
- boiling pasta then draining and tossing in Italian cooking
- brushing phyllo in Greek cooking
- bread making (proof, knead) in German and Eastern European cooking

![Characteristic techniques](figures/cuisine_top_techniques.png)

### 6.3 Characteristic sequences

Contiguous action bigrams/trigrams with ≥ 5% support inside the cuisine, ranked by lift
[`cuisine_characteristic_sequences.csv`]:

| Cuisine | Sequence | Support in | Support elsewhere | Lift |
|---|---|---|---|---|
| Chinese | ADD > STIR_FRY > STIR | 5.7% | 0.1% | 50.2 |
| Indian | ADD > FRY > ADD | 9.1% | 0.6% | 14.2 |
| Thai | STIR_FRY > ADD > STIR_FRY | 6.6% | 0.6% | 11.0 |
| Vietnamese | ADD > STIR_FRY > ADD | 6.6% | 1.2% | 5.8 |
| British-Irish | ROLL > CUT | 5.7% | 1.3% | 4.5 |
| Tex-Mex | BROWN > DRAIN | 5.6% | 1.4% | 4.0 |
| Italian | COOK > DRAIN | 15.3% | 4.7% | 3.3 |
| Spanish | ADD > FRY | 5.2% | 1.7% | 3.1 |
| Moroccan | ADD > BOIL > SIMMER | 8.7% | 3.1% | 2.8 |

### 6.4 How similar are cuisines?

For each cuisine we built the distribution of action transitions and computed the Jensen–Shannon distance between
every pair of cuisines, using equal-size samples [`cuisine_js_distance.csv`]. Between different cuisines the
distance is 0.637 on average (range 0.552–0.728). Two disjoint samples of the **same** cuisine already differ by
0.572 on average (0.497 for Indian, up to 0.625 for Pacific Islands) [`cuisine_js_noise_floor.csv`]. So cuisine
differences are real but modest. Some pairs (Chinese–Thai, Indian–other South-East Asian) are below the average
noise floor and cannot be told apart at this sample size.

Average-linkage clustering gives three clear blocs:
- **East, South and South-East Asian:** Chinese, Thai, Indian, Vietnamese, Korean, Japanese
- **Mediterranean / Latin:** Italian, Greek, French, Mexican, Tex-Mex, Spanish, Portuguese, Moroccan,
  Middle-Eastern, African, Caribbean, South American
- **Northern European / Anglo:** American, Canadian, British-Irish, German, Scandinavian, Eastern European,
  Jewish, Swiss

Pacific Islands and Australian-NZ join only at the top of the tree and belong to none of the three blocs.

![Cuisine dendrogram](figures/cuisine_dendrogram.png)

![Cuisine x action heatmap](figures/cuisine_action_heatmap.png)

### 6.5 Can technique alone identify a cuisine?

Logistic regression (balanced class weights) on the combined fingerprint, stratified 5-fold CV
[`cuisine_classification.csv`]:

| Setting | Macro-F1 | Accuracy | Majority baseline macro-F1 | Chance accuracy |
|---|---|---|---|---|
| all 29 cuisines | 0.092 | 0.104 | 0.018 | 0.034 |
| without American (28) | 0.116 | 0.144 | 0.009 | 0.036 |
| equal size, 200 per cuisine (5 seeds) | 0.105 ± 0.006 | 0.113 | 0.002 | 0.034 |

- Technique carries a **real but weak** cuisine signal: about 3× chance in the balanced setting.
- Accuracy in the first row is below the majority baseline (0.365) because class weighting deliberately trades
  accuracy on American recipes for recall on small cuisines. Macro-F1 is the fair metric here.
- Best recognised: Indian and Chinese (recall 0.32 each), Korean (0.24).
- Worst: German, South American, American and African (0.04 each).
- Strongest features: STIR_FRY for Chinese and Thai, GRIND for Indian, SHRED for Mexican, DRAIN for Italian
  [`cuisine_classification_top_features.csv`, `figures/cuisine_confusion_matrix.png`].

## 7. Deliverable 4 — Cooking Process Complexity Index (CPCI)

### 7.1 Definition (`src/cookproc/complexity.py`)

Seven components were computed per recipe:
- `n_actions`, `n_unique_actions`, `action_entropy` (Shannon, bits), `n_families`
- `n_heat_stages`: separate heating episodes. A stage continues through heat and COMBINE actions (adding to the
  same pot); anything else ends it. So ROAST → GRIND → FRY → SIMMER = 2 stages, and FRY → ADD → SIMMER = 1.
- `n_family_switches`, `n_unique_bigrams`

As planned, near-duplicate components were removed. Going through a fixed priority order, a component was kept only
if |r| ≤ 0.9 with every component already kept [`cpci_components.csv`, `cpci_component_correlation.csv`]:

| Component | Kept | Reason |
|---|---|---|
| n_actions | yes | |
| action_entropy | yes | |
| n_families | yes | |
| n_heat_stages | yes | |
| n_unique_actions | no | r = 0.94 with action_entropy |
| n_family_switches | no | r = 0.92 with n_actions |
| n_unique_bigrams | no | r = 0.98 with n_actions |

**CPCI** = mean of the z-scores of the 4 kept components (each clipped to its 1st–99th percentile), rescaled to
0–100. **Check version:** the first principal component explains 77.7% of the variance with almost equal loadings
(0.51, 0.52, 0.52, 0.45). Its Spearman correlation with CPCI is 0.9995, so the equal-weight index is justified.
As required, toy Recipe A (`CHOP → FRY → SERVE`) scores lower than Recipe B
(`MARINATE → ROAST → GRIND → FRY → SIMMER → GARNISH`) (unit test + `notebooks/05_complexity.ipynb`).

### 7.2 Results

**Relation to recipe characteristics** (Spearman) [`cpci_correlations.csv`]:

| Variable | ρ | n |
|---|---|---|
| number of steps | 0.764 | 225,043 |
| number of ingredients | 0.450 | 225,043 |
| total minutes | 0.378 | 223,532 |
| mean rating (≥ 5 ratings) | −0.002 (p = 0.62) | 49,576 |

- Process complexity is clearly related to, but **different from**, ingredient complexity (ρ = 0.45 only).
- It is related to cooking time.
- It is unrelated to how much users like a recipe.

![CPCI vs time](figures/cpci_time_and_distribution.png)

**By cuisine** [`cpci_by_cuisine.csv`, `cpci_kruskal.csv`, `cpci_dunn_pvalues.csv`]:
- Kruskal–Wallis H = 1,739 (p < 10⁻³⁰⁰), but the effect size is small (ε² = 0.025).
- 181 of 406 cuisine pairs differ (Dunn test, Holm-corrected).
- Simplest medians: Pacific Islands (38.0), Caribbean (38.3), American / Australian-NZ / Canadian (38.4).
- Most complex medians: French (47.7), Italian (47.3), Chinese (46.6).

![CPCI by cuisine](figures/cpci_by_cuisine.png)

**By course** [`cpci_by_course.csv`]: median CPCI rises from beverages (14.1), salads (26.3) and condiments (27.6)
to soups and stews (41.5) and main dishes (45.0).

**By diet** [`cpci_by_diet.csv`]: vegan recipes are simpler (median 33.9) than vegetarian (38.3) and other
recipes (38.9); Kruskal–Wallis p = 6.4 × 10⁻¹⁷².

**Sanity check** [`cpci_extremes.csv`]: the most complex Indian recipes are a Moghul chicken biryani and a malai
kofta curry (33 and 29 actions); the simplest are a lassi and a raita. One failure: an Italian *pastiera
napoletana* scores 0 because only `COMBINE > ADD` was extracted. CPCI can only be as good as the extraction.

## 8. Deliverable 5 — Interactive Cooking Technique Explorer

`streamlit run app/streamlit_app.py`. The app reads precomputed files from `app/data/` (27 MB: up to 600 recipes
per cuisine + 15,000 others, plus all result tables), so it starts quickly and can be deployed. Every technique
family has the same fixed colour on every page.

| Page | What it shows |
|---|---|
| Recipe Analyzer | paste a recipe → highlighted action words, action flow, family profile, CPCI + percentile, 5 most process-similar recipes |
| Cuisine Explorer | characteristic techniques (z-scores), family profile vs all cuisines with CIs, characteristic sequences, technique-flow Sankey |
| Compare Cuisines | 2–4 cuisines: family profiles, action heatmap, difference chart (2 cuisines), JS distances + dendrogram |
| Pattern Explorer | frequent patterns filtered by cuisine, support, length; example recipes per pattern |
| Compare Recipes | two recipes: cosine, edit distance, Jaccard, aligned sequences |
| Complexity | CPCI by cuisine and course, CPCI vs time, component breakdown of one recipe |
| About | summary, methods, extraction accuracy, lexicon |

Every page is smoke-tested (`tests/test_app.py`).

## 9. Limitations

1. **Gold standard.** The 150 gold sequences were drafted by Claude, which also wrote the extraction rules. Scores
   are likely optimistic until a human reviews them (`eval/annotate.py --review`). The optional public corpora
   (TASTEset, English Recipe Flow Graph) and the optional BERT/NER comparison were not used (heavy packages were
   not installed).
2. **Implicit and paraphrased actions** are missed by design ("pour into a greased pan" does not add GREASE;
   "remove the seeds" is not SEED).
3. **Handling verbs are excluded**, so `PLACE`/`POUR` steps are not in the sequences.
4. **Text order ≠ cooking order.** Parallel steps ("meanwhile …") are flattened into one sequence.
5. **Cuisine labels are user tags.** 69% of recipes have none, Food.com is mostly American home cooking, and
   recipes tagged with non-Western cuisines may be adapted versions. Results describe how Food.com users write
   recipes, not cuisines in general.
6. **Weak cluster structure** (silhouette ≈ 0.05): archetypes are soft groupings, not natural types.
7. **Sample-size effects.** Large cuisines get large z-scores; the equal-size comparisons and the JS noise floor
   show that many cuisine differences are modest.

## 10. Conclusion

1. **Extraction.** Cooking actions can be extracted from noisy, lowercased recipe text with high accuracy
   (F1 ≈ 0.96 on a drafted gold set), provided the well-known imperative mis-tagging of spaCy is handled with
   simple clause-start rules and a curated lexicon.
2. **Patterns.** The commonest preparation patterns are generic (`ADD > STIR`, `ADD > MIX > BAKE`). Recipes fall
   into five soft process archetypes rather than sharp types.
3. **Cuisines.** Cuisines have recognisable signature techniques and sequences, and cluster into Asian,
   Mediterranean/Latin and Northern-European/Anglo groups by process alone. Technique on its own identifies a
   cuisine only weakly.
4. **Complexity.** Process complexity varies far more across courses than across cuisines.
5. **Recipe characteristics.** CPCI tracks the number of steps and cooking time, is a different signal from
   ingredient count, and is unrelated to user ratings.

## References

1. Majumder, B. P. et al. *Generating Personalized Recipes from Historical User Preferences.* EMNLP 2019.
2. Wróblewska, A. et al. *TASTEset – Recipe Dataset and Food Entities Recognition Benchmark.* arXiv:2204.07775, 2022.
3. Yamakata, Y., Mori, S., Carroll, J. *English Recipe Flow Graph Corpus.* LREC 2020.
4. Kiddon, C. et al. *Mise en Place: Unsupervised Interpretation of Instructional Recipes.* EMNLP 2015.
5. Pei, J. et al. *PrefixSpan: Mining Sequential Patterns Efficiently by Prefix-Projected Pattern Growth.* ICDE 2001.
6. Monroe, B. L., Colaresi, M. P., Quinn, K. M. *Fightin' Words: Lexical Feature Selection and Evaluation for
   Identifying the Content of Political Conflict.* Political Analysis, 2008.

## Reproducibility

`python scripts/run_all.py` reproduces every number and figure from the two raw CSVs (random seed 42 everywhere;
package versions pinned in `requirements.txt`). `pytest -q` runs 37 tests.
