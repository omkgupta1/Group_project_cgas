# Computational Discovery of Cooking Techniques and Recipe Preparation Patterns

**Submitted by:** Om Kumar Gupta (Roll No. 2023362)
**Program:** B.Tech Computer Science, IIIT Delhi
**Area:** Computational Gastronomy / Natural Language Processing / Data Mining

---

## 1. Summary

This project builds a data-driven framework that reads cooking instructions and finds out **how** food is cooked. Most recipe analysis looks at ingredients. This project looks at the cooking process instead: the actions (chop, boil, fry, bake, roast, mix, simmer, temper and so on) and the order in which they happen.

We will use NLP to pull cooking actions out of recipe text and turn every recipe into a sequence of actions. From these sequences we will build a "preparation fingerprint" for each recipe. We will then find common preparation patterns, compare techniques across cuisines, measure how complex the cooking process is, and study how technique relates to recipe characteristics such as cooking time. Finally we will build an interactive web tool to explore all of this.

---

## 2. Motivation

- A recipe is a procedure as much as a list of ingredients. Two dishes with similar ingredients can be cooked in very different ways.
- Cuisines are known for their techniques (for example tempering in Indian cooking, stir-frying in Chinese cooking, braising in French cooking). These differences are easy to describe in words but have not been measured at scale.
- Recipe instructions are free text, so the process information is hidden. Extracting it is a good NLP problem.

### How this differs from earlier work

| Work | Unit of analysis | Representation |
|---|---|---|
| Assignment 1 | Ingredients | Recipe → set of ingredients |
| Assignment 2 | Ingredients / flavour | Ingredient combinations |
| Ingredient-based Recipe Complexity Index (related project) | Ingredient diversity, recipe size, ingredient categories | Ingredient features |
| **This project** | **Cooking actions and their order** | **Recipe → cooking-process sequence** |

This project compares **techniques**, not ingredient combinations. Its complexity measure asks: *how complicated is the cooking process itself?*

---

## 3. Research Questions

1. How accurately can cooking actions be extracted from free-text recipe instructions?
2. What are the most common preparation patterns (action sequences) across recipes?
3. Which techniques and technique sequences are characteristic of each cuisine?
4. How complex are cooking processes, and how does this complexity vary across recipes and cuisines?
5. How do preparation techniques relate to recipe characteristics such as total time, number of steps, course and diet?

---

## 4. Deliverables

### Deliverable 1: Cooking Action Extraction (NLP component)

An NLP pipeline that extracts cooking actions and techniques from recipe instructions.

**Example**

```
"Chop the onions and fry them in oil.
 Add tomatoes and simmer for 10 minutes."
            ↓
CHOP → FRY → ADD → SIMMER
```

**Method**
- Split instructions into sentences and then into clauses ("chop the onions **and** fry them" gives two actions).
- Use part-of-speech tagging and dependency parsing (spaCy) to find the main verb of each clause. Recipe text is written in the imperative ("Chop the onions"), and general-purpose taggers often mislabel the first verb as a noun, so we add rules: an imperative verb is usually the root, has no subject, and is often the first word.
- Match verbs against a curated **cooking-action lexicon** and map synonyms and phrases to one canonical action (sauté / saute → SAUTE, "bring to a boil" → BOIL, "deep fry" → DEEP_FRY, "set aside" → REST).
- Group actions into technique families: Preparation (chop, dice, peel, grate), Combining (mix, stir, whisk, fold, add), Dry heat (bake, roast, grill, toast), Wet heat (boil, simmer, steam, poach), Fat-based heat (fry, sauté, deep fry, temper), Cold/rest (marinate, chill, soak, rest) and Finishing (garnish, sprinkle, serve).
- Optional: train a token-classification (NER) model on an annotated corpus that has a cooking-process entity type, and compare it with the rule-based method.

**Evaluation**
- Hand-annotate 150–200 recipes with the correct action sequence (gold standard).
- Report precision, recall and F1 for extracted actions, and normalized edit distance between predicted and gold sequences.
- Optionally, also test on public annotated corpora (see Section 5).

### Deliverable 2: Recipe Preparation Fingerprint

A computational representation of each recipe based on its techniques and their order, and the discovery of common preparation patterns.

This is different from Assignment 1's *Recipe → Ingredient* representation. Here it is *Recipe → Cooking-process representation*.

**Fingerprint components**
- Bag of actions (TF-IDF weighted counts of canonical actions).
- Technique-family profile (share of prep / combine / dry heat / wet heat / fat heat / cold / finish).
- Ordered n-grams of actions (bigrams and trigrams such as CHOP → FRY, FRY → SIMMER).
- Action transition matrix (first-order Markov chain for the recipe).
- Position features (which actions come early, middle or late).
- Optional: dense action embeddings learned from action sequences (word2vec-style).

**Pattern discovery**
- Frequent and closed sequential pattern mining (PrefixSpan / BIDE).
- Clustering of fingerprints to find "process archetypes" (for example a "prep → fry → simmer" curry archetype and a "mix → bake" baking archetype).
- Recipe similarity based on process (cosine similarity on fingerprints and sequence edit distance).

### Deliverable 3: Cross-Cuisine Cooking Technique Analysis

Compare the distribution and order of cooking techniques across cuisines to find techniques that are characteristic of each cuisine.

**Example of the kind of result expected**

```
Cuisine A → sauté → simmer → roast
Cuisine B → marinate → grill → bake
Cuisine C → temper → boil → simmer
```

**Method**
- Technique frequency per cuisine, normalized by number of recipes.
- Characteristic techniques using weighted log-odds ratio with an informative Dirichlet prior, and TF-IDF at cuisine level.
- Characteristic sequences: sequential patterns with high support inside a cuisine and low support elsewhere (lift / discriminative pattern mining).
- Cuisine-level transition matrices and Jensen–Shannon divergence between cuisines, followed by hierarchical clustering of cuisines by technique.
- Cuisine classification from process-only features, to test how much cuisine identity is carried by technique alone (compared with a majority-class baseline).

### Deliverable 4: Cooking Process Complexity Analysis

A measure of how complex the cooking **process** is, based on the number, diversity and order of techniques.

```
Recipe A: Chop → Fry → Serve                                  → simple process
Recipe B: Marinate → Roast → Grind → Fry → Simmer → Garnish   → complex process
```

**Proposed Cooking Process Complexity Index (CPCI)** built from:
- Number of actions (process length).
- Number of distinct actions.
- Shannon entropy of the action distribution.
- Number of technique families used.
- Number of distinct heat stages (separate heating steps such as roast then fry then simmer).
- Number of switches between technique families along the sequence.
- Transition diversity (distinct action bigrams).

Components are standardized and combined (equal-weight z-score sum, with a PCA-based weighting as a check).

**Analysis**
- Distribution of CPCI across recipes and cuisines (statistical tests such as Kruskal–Wallis with post-hoc comparisons).
- Relationship between CPCI and recipe characteristics: total time, number of steps, course, diet and ratings where available.
- Correlation of CPCI with ingredient count, to show that process complexity is a different signal from ingredient complexity.

### Deliverable 5: Interactive Cooking Technique Explorer

An interactive web app to explore techniques, sequences and cuisine patterns.

**Planned views**
- **Recipe Analyzer:** paste any recipe and see its action sequence, fingerprint and complexity score.
- **Cuisine Explorer:** characteristic techniques per cuisine, cuisine × technique heatmap and technique-flow diagrams.
- **Pattern Explorer:** frequent preparation sequences, filterable by cuisine and length.
- **Compare Recipes:** two recipes side by side with process similarity.
- **Complexity View:** complexity distributions by cuisine and course.

---

## 5. Data

### Main dataset: Food.com Recipes and Interactions (Kaggle)

The project uses the **Food.com Recipes and Interactions** dataset from Kaggle (Majumder et al., 2019). It contains recipes scraped from Food.com along with user reviews and ratings.

| File | Fields used | Use in this project |
|---|---|---|
| `RAW_recipes.csv` | `id`, `name`, `steps` (ordered list of instruction steps), `n_steps`, `tags`, `minutes`, `n_ingredients`, `ingredients`, `nutrition` | Instruction text for action extraction (D1–D2); cuisine labels from `tags` (D3); time, steps and ingredient count for complexity analysis (D4) |
| `RAW_interactions.csv` | `recipe_id`, `rating` | Average rating and number of ratings per recipe (D4) |

**Cuisine labels:** Food.com has no separate cuisine column. Cuisine is taken from the `tags` list, which contains cuisine tags such as *italian, mexican, indian, chinese, thai, greek, french, japanese* and *middle-eastern*. Recipes with no cuisine tag are still used for D1, D2 and D4, but are left out of the cross-cuisine analysis (D3). Recipes with more than one specific cuisine tag are also left out of D3. Only cuisines with at least 200 recipes are compared.

### Small annotated corpora for evaluation (optional)

| Corpus | What it gives | Use |
|---|---|---|
| **TASTEset** | Recipes annotated with entities including cooking PROCESS | Training/evaluating an optional NER-based action extractor |
| **English Recipe Flow Graph corpus** | 300 English recipes annotated with cooking actions and step order | Extra check of extraction and ordering |

The main evaluation is a hand-labelled gold set of 150–200 Food.com recipes (see Deliverable 1).

---

## 6. Tools and Technology

- **Language:** Python 3.10+
- **NLP:** spaCy (en_core_web_sm / en_core_web_trf), optional Hugging Face Transformers for NER
- **Data:** pandas, NumPy, PyArrow (Parquet)
- **Mining and ML:** scikit-learn, SciPy, statsmodels, prefixspan, NetworkX, gensim (optional), UMAP
- **Visualization:** Plotly, Matplotlib/Seaborn
- **Web app:** Streamlit
- **Testing:** pytest

---

## 7. Evaluation Plan

| Component | How it is evaluated |
|---|---|
| Action extraction | Precision / recall / F1 and sequence edit distance against 150–200 hand-annotated recipes and public annotated corpora |
| Fingerprints and patterns | Cluster quality (silhouette), manual inspection of archetypes, stability across random samples |
| Cross-cuisine analysis | Statistical significance (log-odds z-scores, bootstrap confidence intervals), classification accuracy vs baseline |
| Complexity index | Internal consistency of components, correlation with time and number of steps, comparison with ingredient-based complexity |
| Explorer app | Working demo covering all five deliverables |

---

## 8. Timeline (indicative)

| Week | Work |
|---|---|
| 1 | Data collection, cleaning, exploratory analysis, cuisine label mapping |
| 2–3 | Deliverable 1: action lexicon, extraction pipeline, gold annotation, evaluation |
| 4 | Deliverable 2: fingerprints, sequential pattern mining, clustering |
| 5 | Deliverable 3: cross-cuisine analysis |
| 6 | Deliverable 4: complexity index and analysis |
| 7 | Deliverable 5: interactive explorer |
| 8 | Final report, figures, presentation and demo |

---

## 9. Expected Outcomes

- A reusable pipeline that turns recipe text into cooking-action sequences, with measured accuracy.
- A library of common preparation patterns and process archetypes.
- Evidence of which techniques and sequences define each cuisine.
- A cooking-process complexity index and findings on how complexity varies by cuisine and relates to cooking time.
- An interactive explorer for demonstration.

---

## 10. Limitations

- Recipe text is noisy and informal and some actions are implied rather than written.
- Food.com has no cuisine field, so cuisine comes from user tags. Many recipes have no cuisine tag and some cuisines will have few recipes.
- Food.com is a mostly American home-cooking site, so recipes tagged with a non-Western cuisine may be adapted versions and not traditional ones.
- Instruction order may not always match real cooking order (some steps run in parallel).
- All results come from one source, so they describe how Food.com users write recipes and may not hold for all of a cuisine.

---

## 11. References

1. Majumder, B. P. et al. *Generating Personalized Recipes from Historical User Preferences.* EMNLP 2019. (Source of the Food.com Recipes and Interactions dataset, available on Kaggle.)
2. Wróblewska, A. et al. *TASTEset – Recipe Dataset and Food Entities Recognition Benchmark.* arXiv:2204.07775, 2022.
3. Yamakata, Y., Mori, S., Carroll, J. *English Recipe Flow Graph Corpus.* LREC 2020.
4. Kiddon, C. et al. *Mise en Place: Unsupervised Interpretation of Instructional Recipes.* EMNLP 2015.
5. Pei, J. et al. *PrefixSpan: Mining Sequential Patterns Efficiently by Prefix-Projected Pattern Growth.* ICDE 2001.
6. Monroe, B. L., Colaresi, M. P., Quinn, K. M. *Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict.* Political Analysis, 2008.
