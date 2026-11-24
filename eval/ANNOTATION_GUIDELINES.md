# Annotation guidelines for the gold action sequences

Each gold record is the ordered list of cooking actions a recipe's instructions **explicitly ask the cook to do**.
Labels are the canonical names from `resources/cooking_actions.yaml`. If a real cooking technique is not
in the lexicon, write a new UPPERCASE name anyway (it then counts as a miss for the extractor, which is fair).

## Count
- Every imperative cooking verb, in text order, once per mention: "chop the onions and fry them" → `CHOP, FRY`.
- Coordinated verbs: "drain, rinse and chop" → `DRAIN, RINSE, CHOP`.
- Optional / conditional actions that are written as instructions: "if desired, garnish with parsley" → `GARNISH`.
- Accompanying gerunds that describe something the cook does: "simmer, stirring occasionally" → `SIMMER, STIR`.
- Multi-word expressions as one action: "bring to a boil" → `BOIL`, "let cool" → `COOL`, "set aside" → `REST`,
  "deep fry" → `DEEP_FRY`, "heat through" → `WARM`, "cut in the butter" → `CUT_IN`.
- Setup actions: "preheat oven" → `PREHEAT`, "heat oil" → `HEAT`, "grease a pan" → `GREASE`, "line a tray" → `LINE`.

## Do not count
- Handling / moving: place, put, pour, transfer, remove, cover, flip, spoon, scoop, return, divide.
- Purpose infinitives: "stir **to combine**", "toss **to coat**" → only `STIR`, `TOSS`.
- Words used as nouns/adjectives: "add **chopped** onions", "until golden **brown**", "**brown** sugar".
- States and results: "until **thickened**", "when **cool**", "until it **boils**" (no instruction to the cook).
- Time references: "before **serving**" (but "**serve** hot" counts).
- Heat-level changes: "reduce heat to low", "lower the heat".
- Non-instructions: "enjoy!", "this freezes well", "makes 12 cookies".

## Status
The current `gold_annotations.jsonl` was **drafted by Claude** (field `annotator: "claude-draft"`) following these
rules, reading only the recipe text (not the extractor output). It must be reviewed by a human
(`python eval/annotate.py --review`) before the accuracy numbers are treated as final.
