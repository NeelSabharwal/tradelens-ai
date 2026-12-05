# Brief: EXT-F2, intent model comparison table (Tier: routine, analysis only)

Worktree: `/home/neelsabharwal/projects/tradelens-f2` (branch `feat/ext-f2-model-compare`). It has no `.venv`, so use:
- `V=/home/neelsabharwal/projects/tradelens-ai/.venv/bin`
- `PYTHONPATH=$PWD/src nice -n 19 $V/python -m pytest -q -m "not slow" -p no:cacheprovider`

`setfit==1.2.0`, `sentencepiece==0.2.3` and `protobuf==7.36.2` are installed in the venv. Add those pins to
`requirements.txt`. The DeBERTa and MiniLM weights are in the HF cache.

Make `tests/test_model_compare.py` pass and keep every other test green. The config keys `classifier.compare_models`
and `classifier.setfit` exist.

## 1. `src/tradelens/intent_models.py`
- `finetune(train_df, val_df, cfg, seed, out_dir=None, base=None)`: when `base` is given, use it instead of
  `settings["base"]` for the tokenizer and model. Nothing else changes.

## 2. New `src/tradelens/model_compare.py`
- `EmbeddingLogReg(embedder, seed, C=1.0)`:
  - `.fit(texts, labels)` encodes with `normalize_embeddings=True` and fits `LogisticRegression(max_iter=2000,
    random_state=seed)`, returning self.
  - `.predict(texts) -> list[str]`.
- `train_setfit(train_df, cfg, seed, model_id)`: lazily import `setfit`, train with `cfg["classifier"]["setfit"]` and
  the seed, and return an object with `.predict(texts) -> list[str]`.
- `compare_table(rows)` returns `family, n_seeds, macro_f1_mean, macro_f1_sd, accuracy_mean, oos_recall_mean,
  train_s_mean`.
  - Use a sample sd (0 for one seed).
  - Sort by `macro_f1_mean` descending.
- `run_family(family, model_id, train_df, val_df, cfg, seed)` returns a row dict `family, seed, macro_f1, accuracy,
  oos_recall, train_s`, using `intent_models.metrics` over the config classes on val.
  - `distilbert` and `deberta_v3_small` use `finetune(..., base=model_id)` with no `out_dir`. Take its best-epoch
    `val_metrics`.
  - `minilm_lr` uses `SentenceTransformer(model_id, device="cpu")` with `EmbeddingLogReg`.
  - `setfit_minilm` uses `train_setfit`.

## 3. New `scripts/compare_intent_models.py` (Claude runs it; you do not)
- Use `intent_models.load_validation_data(cfg)` only, and run every family × `cfg["classifier"]["seeds"]`.
- Accept `--families` to run a subset.
- Write `artifacts/intents/model_compare_val.json` (per-seed rows, the table, config hash, git commit, dataset
  sha256) and `.csv`, plus `reports/tables/model_compare_val.{csv,md}`.
- Never name the test split, the hard or outsider files, or `rag_test`.
- Add `make compare-intent-models`.

## Rules
- Pytest only. Don't download models, train, or run the script.
- Out of scope: `tests/`, `configs/`, `data/`, `artifacts/`, `coord/`, `app/`.

## Done
- The full not-slow suite passes.
- `$V/ruff check .` is clean, and `ruff format --check` passes on the changed files.
- Do not commit.
