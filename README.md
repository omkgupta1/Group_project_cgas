# Cooking Process Mining

**Computational Discovery of Cooking Techniques and Recipe Preparation Patterns**
Om Kumar Gupta (2023362), B.Tech CSE, IIIT Delhi

Recipes are usually analysed by their *ingredients*. This project analyses the *cooking process*: it turns the
instructions of 229,189 Food.com recipes into sequences of cooking actions

```
"Chop the onions and fry them in oil. Add tomatoes and simmer for 10 minutes."
        ->  CHOP -> FRY -> ADD -> SIMMER
```

and uses those sequences to find common preparation patterns, compare techniques across 29 cuisines, and measure
how complex a cooking process is. An interactive Streamlit app shows everything.

| Deliverable | Where |
|---|---|
| D1 Cooking-action extraction (NLP) | `src/cookproc/extract_actions.py`, `resources/cooking_actions.yaml`, `eval/` |
| D2 Preparation fingerprint + patterns | `src/cookproc/fingerprint.py`, `src/cookproc/patterns.py` |
| D3 Cross-cuisine technique analysis | `src/cookproc/cuisine_analysis.py` |
| D4 Cooking Process Complexity Index | `src/cookproc/complexity.py` |
| D5 Interactive explorer | `app/` |
| Report | `reports/final_report.md` |

## Setup

Python 3.10+ (3.12 used; Python 3.14 is too new for spaCy at the time of writing).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                          # makes `import cookproc` work everywhere
python -m spacy download en_core_web_sm
```

## Data

The only dataset is **Food.com Recipes and Interactions** (Majumder et al., EMNLP 2019) on Kaggle.
Only `RAW_recipes.csv` and `RAW_interactions.csv` are needed (about 644 MB unzipped).

Option A, Kaggle CLI (needs an API token in `~/.kaggle/kaggle.json`, created at kaggle.com -> Settings -> API):

```bash
kaggle datasets download shuyangli94/food-com-recipes-and-user-interactions -f RAW_recipes.csv -p data/raw --unzip
kaggle datasets download shuyangli94/food-com-recipes-and-user-interactions -f RAW_interactions.csv -p data/raw --unzip
```

Option B: download the zip from the Kaggle page by hand and put the two CSVs in `data/raw/`.

## Running

Everything, from raw CSVs to the app data, with one command:

```bash
python scripts/run_all.py            # full data, about 20 minutes on a 10-core laptop
python scripts/run_all.py --sample   # quick check on 5,000 recipes (writes *_sample files)
```

Or phase by phase:

| Step | Command | Main outputs |
|---|---|---|
| 0 | `python scripts/00_inspect_raw.py` | raw counts, tag vocabulary (`reports/tag_counts.csv`) |
| 1 | `python scripts/01_prepare_data.py` | `data/interim/recipes.parquet`, `reports/cuisine_counts.csv` |
| 2 | `python scripts/02_extract_actions.py` | `data/processed/actions.parquet`, `action_details.parquet` |
| 2 eval | `python eval/evaluate_extraction.py` | `reports/extraction_eval.csv`, `extraction_examples.md` |
| 3 | `python scripts/03_build_fingerprints.py` | fingerprints, `reports/patterns_*.csv`, `archetypes.csv` |
| 4 | `python scripts/04_cuisine_analysis.py` | `reports/cuisine_*.csv` + figures |
| 5 | `python scripts/05_complexity.py` | `data/processed/complexity.parquet`, `reports/cpci_*.csv` |
| 6 | `python scripts/06_build_app_data.py` | `app/data/` (27 MB, small enough to deploy) |

Results notebooks (they only load saved results and call `src/`): `notebooks/01_eda.ipynb` ... `05_complexity.ipynb`.

Tests: `pytest -q` (37 tests, including the README example and the CPCI toy check).

## The app

```bash
streamlit run app/streamlit_app.py
```

Pages: Recipe Analyzer (paste any recipe), Cuisine Explorer, Compare Cuisines, Pattern Explorer,
Compare Recipes, Complexity, About.

## Gold annotations

`eval/gold_annotations.jsonl` holds 150 test recipes (stratified by cuisine and length). The labels were
**drafted by Claude** following `eval/ANNOTATION_GUIDELINES.md`, before the extractor was evaluated on them.
They should be checked by a person:

```bash
python eval/annotate.py --review     # Enter = accept, or type the corrected sequence
python eval/evaluate_extraction.py   # re-compute the accuracy table afterwards
```

## Folder layout

```
config.yaml            all paths, thresholds and the random seed (42)
resources/             cooking_actions.yaml (lexicon, 10 families), cuisine_map.yaml (tags -> cuisine/course)
src/cookproc/          library code (one module per deliverable + data_loading, preprocess, plotting, utils)
scripts/               numbered pipeline scripts + run_all.py
eval/                  gold sample, annotation guidelines + tool, evaluation scripts
notebooks/             EDA and result notebooks
app/                   Streamlit app (streamlit_app.py, pages/, data/)
tests/                 pytest
data/                  raw / interim / processed (not in git)
reports/               result tables (CSV), figures, final_report.md
```
