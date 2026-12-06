# Brief: EXT-F1, richer intent training data (Tier: CRITICAL, classifier core and leakage)

Make `tests/test_ext_f1.py` pass and keep every other test green. The config keys are already in
`configs/config.yaml`: `intents.llm_variants`, `llm_paraphrases_per_seed`, `hard_negatives_per_seed`, the `paraphraser`
text, `classifier.class_weights`, and `classifier.curve_sizes`.

## 1. `src/tradelens/intents.py`
- `load_llm_variants(path, seeds, cfg) -> DataFrame[text,label,group_id,source]`. Read the CSV (`dtype=str`,
  `keep_default_na=False`); its columns are `text,label,group_id,source,model`. Raise `ValueError` when:
  - `text` is empty;
  - `source` is not `llm_paraphrase` / `hard_negative`;
  - `label` is not a configured class;
  - `group_id` is not a seed group;
  - an `llm_paraphrase` label differs from its seed's label;
  - a `hard_negative` label equals its seed's label. The message must contain "hard negative".
  Return the rows without `model`.
- `expand(seeds, cfg, seed, llm_variants=None)`:
  - The existing rule-based rows stay exactly as now: same order, same rng use.
  - Then, if `llm_variants` is given, append per group, in file order, up to `llm_paraphrases_per_seed` paraphrases
    and `hard_negatives_per_seed` hard negatives.
  - Skip texts already in `seen`.
  - Append the LLM rows after all rule-based rows, so the rule-based frame is unchanged.
- `build_dataset`: if `settings.get("llm_variants")` is set, the file must exist (raise `FileNotFoundError` otherwise).
  Load it with `load_llm_variants` and pass it to `expand`. Add `n_llm_rows` to the metadata.
  Dedup and `group_split` apply as now. Hard negatives keep their seed's `group_id`, so a group never crosses splits.

## 2. `src/tradelens/intent_models.py`
- `class_weights(labels, classes) -> list[float]`: balanced `n / (k_present * count)`, where `k_present` = the number of
  classes present in `labels`, and 0.0 for an absent class. (Test: labels a,a,a,b with classes a,b give 4/(2·3) and 4/(2·1).)
- `resolve_curve_sizes(sizes, n_train) -> list[int]`: `"all"` → n_train; drop sizes > n_train; dedupe; ascending.
  Use it wherever `curve_sizes` is resolved now.
- `finetune`: when `cfg["classifier"].get("class_weights") == "balanced"`, use `torch.nn.CrossEntropyLoss(weight=…)`
  with weights from the train labels. Keep everything else in AC4.6 unchanged: lr, epochs, batch, wd, warm-up and
  epoch choice by val macro-F1.

## 3. `scripts/generate_intent_variants.py` (new; run later by Claude, not by you)
- `neighbours(labeling_md_path, classes) -> dict[label, list[label]]`: parse `data/intents/LABELING.md`. Each class
  section's near-miss lines end with a backticked class name; collect those, unique, preserving order.
- `parse_lines(raw, n) -> list[str]`: strip numbering and bullets ("1.", "2)", "-", "*"), drop empty lines, return the
  first n.
- `paraphrase_prompt(text, label, definition, n)` and `hard_negative_prompt(text, seed_label, target_label,
  target_definition, n)`: plain instructions.
  - Paraphrases keep the intent, vary wording and length, keep any asset/indicator words, and add no new facts.
  - Hard negatives reuse much of the seed's vocabulary but clearly belong to the target intent, given its definition.
  - Both ask for one question per line, n lines, nothing else.
- `generate_rows(seeds, generate, neighbours, n_paraphrases, n_negatives, model, seed) -> DataFrame[text,label,
  group_id,source,model]`.
  - For each seed, call `generate` once for paraphrases.
  - For hard negatives, pick target labels from `neighbours[label]` deterministically (rotate with `seed` and the row
    index), one call per target, and take one line from each call. If `n_negatives` exceeds the number of
    neighbours, cycle through them.
  - Label hard negatives with the target label. Keep the seed's group_id.
  - Drop duplicates and lines equal to the seed.
- `ollama_generate(model, seed, temperature=0.8)` returns a function that POSTs to `http://127.0.0.1:11434/api/generate`
  (stream false, options seed and temperature) using the standard library (`urllib.request`).
- `main()`: args `--model qwen2.5:7b-instruct`, `--out` (default from config), `--seed 42`.
  - Load the seeds with `intents.load_seeds`; read the class definitions (each section's first paragraph) from
    LABELING.md.
  - Write the CSV with `lineterminator="\n"`, and print the counts.
  - It must never name the hard set files or the RAG test file (the test greps for this).

## Rules
- Run pytest only (`-m "not slow"`). Don't call Ollama, download models, or train. Never use FREEZE=1 or touch the sealed
  files.
- `tests/test_ext_f1.py::test_committed_variants_file_is_valid_and_covers_every_seed` needs the real generated CSV,
  which Claude creates afterwards. It is the only test allowed to fail when you finish (file not found).
- Out of scope: `tests/`, `configs/`, `data/`, `artifacts/`, `models/`.

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes, except the one test named above.
- `.venv/bin/ruff check .` is clean, and `ruff format --check` passes on the changed files.
- Do not commit.
