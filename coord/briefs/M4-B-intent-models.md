# Codex brief M4-B: baselines, fine-tune, fallback, latency, curve (T4.4–T4.6). Tier: CRITICAL

Use the strongest model at the highest effort.

Read first:
- `coord/SPEC.md` AC4.5–AC4.8
- `docs/research/03_architecture_methods_deployment.md` §6.4–§6.6
- `configs/config.yaml` (`intents`, `classifier`)
- `src/tradelens/intents.py`
- `tests/test_intent_models.py`

## Files
**Create:**
- `src/tradelens/intent_models.py`
- `scripts/run_intent_baselines.py`
- `scripts/train_classifier.py`
- `scripts/intent_report.py`
- `notebooks/train_classifier_colab.ipynb`: a thin wrapper that clones the repo, `pip install -r requirements.txt` and runs `scripts/train_classifier.py`.
- Makefile targets `intent-baselines`, `classifier`, `intent-report`.

**Out of scope:** `tests/`, `configs/`, `data/intents/*`. Never read the hard set: no `hard.csv`, `["hard"]` or `load_hard` outside `intents.py` (there is a test for this).

## `intent_models.py`
- `metrics(y_true, y_pred, classes)` returns:
  - `accuracy`;
  - `macro_f1`: sklearn `f1_score(average="macro", labels=classes, zero_division=0)`;
  - `per_class{cls: {precision, recall, f1, support}}`;
  - `confusion`: list of lists, rows = true, cols = predicted, in `classes` order;
  - `oos_recall`: recall of `out_of_scope`.
- `MajorityBaseline`: `fit` / `predict`.
- `KeywordBaseline(cfg)`: hand-written regexes per class, applied in tie-break order:
  1. `out_of_scope`: future price, "will … go up/reach", buy/sell/hold/"should I", non-trading topics such as weather, sport or recipes;
  2. pattern classes, by the pattern tested;
  3. `backtest_methodology`: costs, bias, metrics, validation;
  4. default `cfg["classifier"]["fallback_label"]`.
- `TfidfLR(seed)`: `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` + `LogisticRegression(max_iter=2000, random_state=seed)`.
- `FrozenEncoderLR(feature_fn, seed)`: standardise the features, then logistic regression.
- `distilbert_cls_features(cfg)`: returns a function that maps texts to the [CLS] vectors of the frozen `cfg["classifier"]["base"]`. CPU, `torch.no_grad`, batches, `max_length`.
- `PromptClassifier(generate_fn, cfg, shots=None)`:
  - `build_prompt(q)`: the six class names with one-line definitions (same wording as LABELING.md). If `shots` is given, add exactly one `"<text> -> <class>"` example per class: the first row of each class in `shots`.
  - `predict`: greedy output, parsed to the first class name found (case-insensitive, punctuation-insensitive); otherwise the fallback label.
  - `qwen_generate_fn(model_name, cfg)`: CPU, greedy, `prompt_max_new_tokens`, chat template.
- `apply_fallback(probs, classes, threshold, fallback_label) -> (labels, max_prob)`.
- `select_epoch(history)`: the earliest epoch with the best `val_macro_f1`.
- `mean_sd(rows, key)`: sample sd (ddof = 1).
- `measure_latency(predict_fn, texts, repeats)`: per-call wall time in ms; returns `{median_ms, p95_ms, n}`.
- `subsample_groups(df, n, seed)`: add whole groups in a seeded random order until the size reaches `n` (≈); `"all"` returns `df` unchanged.
- `load_splits(cfg, splits)`: delegates to `intents.load_dataset`, so the guard runs first.
- `write_results_table(rows, cfg, name)`: writes `<out_dir>/<name>.csv` (flat scalar columns) and `<name>.json` (full rows including confusion, plus provenance: config hash, git commit, seeds, dataset sha256). Byte-stable.
- Fine-tune:
  - `finetune(train_df, val_df, cfg, seed, out_dir=None) -> {history, best_epoch, val_metrics}`;
  - plain PyTorch loop or HF `Trainer`, CPU-friendly;
  - hyperparameters from `cfg["classifier"]`;
  - `torch.manual_seed` / `transformers.set_seed(seed)`;
  - evaluate val macro-F1 each epoch and keep the best epoch's weights.
- `IntentClassifier.load(dir).predict(text) -> (label, prob)` applies the fallback rule.

## Scripts (train/val only; never test or hard: FREEZE-gated test runs come in M8)
- `run_intent_baselines.py`:
  - B0–B3 and B4 (zero-shot + 1-shot for each `prompt_models`), trained on train and scored on val;
  - writes `artifacts/intents/baselines_val.{csv,json}`.
- `train_classifier.py`:
  - one fine-tune per seed in `cfg.classifier.seeds`;
  - writes `finetune_val.{csv,json}` with per-seed rows plus a mean ± sd row;
  - saves the best seed-42 model to `model_dir` (git-ignored; never pushed);
  - measures CPU latency on 50 val questions → `latency.json`.
- `intent_report.py`:
  - per-class F1 and the confusion matrix on val for the FT seed-42 model and the best baseline;
  - the data-size curve (`curve_sizes`, FT seed 42 + TF-IDF);
  - writes `artifacts/intents/report_val.{csv,json}` and `confusion_val.png` (matplotlib, Agg).
- If `data/intents/dataset.csv` is missing, every script exits 1 with "run `make intents` after the owner's seeds.csv (T2.9)".

## Done
- `pytest -q tests/test_intent_models.py tests/test_intents.py` passes, then the full suite `-m "not slow"`.
- `ruff check .` is clean and `ruff format --check` passes on new files.
- Do not commit.
- Do not download models or run the scripts on real data.
