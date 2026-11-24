# CLAUDE.md — Cooking Process Mining

Course project by Om Kumar Gupta (IIIT Delhi): **Computational Discovery of Cooking Techniques and Recipe Preparation Patterns**.
Full spec: `PROJECT_PROPOSAL.md` (what) and `CLAUDE_CODE_PROMPT.md` (how, phase by phase).

## Idea in one line
Turn recipe instructions into cooking-action sequences (`CHOP → FRY → ADD → SIMMER`), then mine patterns,
compare cuisines, score process complexity (CPCI), and show it all in a Streamlit app.

## Rules for working here
- **No git commits at all.** The user makes the single final commit. Keep `.gitignore` up to date only.
- **Simple, explainable code.** The user must explain every line in a viva: small functions, clear names,
  comments on *why*, no clever tricks. Logic lives in `src/cookproc/`; notebooks only call it.
- Work in phases; stop at each checkpoint and wait for the user's "go".
- Develop on a sample (`sample_size` in `config.yaml`) before running on full data.
- Never invent numbers. Every reported result must come from code that was run.
- Random seed is 42 everywhere (`config.yaml` → `seed`).
- Ask before downloading >500 MB or installing heavy packages (torch, transformers, gensim, en_core_web_trf).

## Environment
- Python 3.12 in `.venv/` (system default 3.14 is too new for spaCy).
- `source .venv/bin/activate` then `pip install -r requirements.txt && pip install -e .`
- spaCy model: `python -m spacy download en_core_web_sm`
- Data: `kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data/raw --unzip`
  (token in `~/.kaggle/kaggle.json`; never read or print it).

## Folder layout
```
config.yaml            all paths, thresholds, seed
resources/             cooking_actions.yaml (lexicon), cuisine_map.yaml (tag -> cuisine/course)
src/cookproc/          library code (data_loading, preprocess, extract_actions, fingerprint,
                       patterns, cuisine_analysis, complexity, utils)
scripts/               01_..05_ numbered pipeline scripts + run_all.py
eval/                  gold annotations + evaluation
notebooks/             EDA and result notebooks (call src/, no hidden logic)
app/                   Streamlit explorer
tests/                 pytest
data/raw|interim|processed   (git-ignored)
reports/               figures + final_report.md
```

## Data notes
- Only dataset: Food.com `RAW_recipes.csv` + `RAW_interactions.csv`.
- `steps`, `tags`, `ingredients`, `nutrition` are list-like strings → parse with `ast.literal_eval`.
- Ratings of 0 = review without rating → treat as missing.
- Cuisine comes only from explicit tags (via `resources/cuisine_map.yaml`); 2+ specific cuisines → `None`.

## How to run
```
python scripts/run_all.py [--sample]     # everything, raw CSVs -> app data (~20 min full)
pytest -q                                # 37 tests
streamlit run app/streamlit_app.py       # the explorer
python eval/annotate.py --review         # human review of the Claude-drafted gold labels
```
Individual steps: scripts/00_inspect_raw.py, 01_prepare_data.py, 02_extract_actions.py, eval/evaluate_extraction.py,
eval/no_action_chunks.py, 03_build_fingerprints.py, 04_cuisine_analysis.py, 05_complexity.py, 06_build_app_data.py.

## Key decisions (agreed or documented)
- Cuisine map: grouped labels, broad continent tags never used, specific tag wins (overrides), tex-mex own cuisine.
- Course: first match in course_priority (dish types before meal times).
- Lexicon: 129 actions, 10 families (added ASSEMBLE, HEAT_OTHER); handling verbs (place/pour/remove...) are NOT actions.
- SETUP family excluded from analysis (config analysis.exclude_families); recipes need >= 2 actions.
- CPCI keeps n_actions, action_entropy, n_families, n_heat_stages (others dropped: |r| > 0.9).
- Family colours fixed in src/cookproc/plotting.py (validated categorical palette; HEAT_OTHER/SETUP grey).
- Gold set (eval/gold_annotations.jsonl) is Claude-drafted -> must be human-reviewed; report says so.

## Results snapshot (all from code that was run)
- 229,189 clean recipes; 2,188,772 actions; 225,043 recipes used for D2-D4; 29 cuisines >= 200 recipes.
- Extraction F1 0.956 (baseline 0.675, spaCy-only 0.697) on 150 test recipes.
- k-means k=5 archetypes, silhouette ~0.056 (weak structure).
- Cuisine classification macro-F1 0.09-0.12 vs chance 0.034; JS between cuisines 0.637 vs same-cuisine floor 0.572.
- CPCI: rho 0.76 steps, 0.45 ingredients, 0.38 minutes, ~0 rating; cuisine effect small (eps^2 0.025).

## Phase status
- [x] Phase 1 — Data prep + EDA
- [x] Phase 2 — D1 Action extraction (+ gold draft, evaluation)
- [x] Phase 3 — D2 Fingerprints + patterns + archetypes
- [x] Phase 4 — D3 Cross-cuisine analysis
- [x] Phase 5 — D4 Complexity (CPCI)
- [x] Phase 6 — D5 Streamlit app
- [x] Phase 7 — Tests, run_all, README, final report
- [ ] Human review of gold annotations (user), optional: TASTEset / flow-graph corpus, BERT NER, en_core_web_trf, gensim
