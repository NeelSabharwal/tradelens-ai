# Brief: EXT-F3b, ship the calibrated decision rule (Tier: CRITICAL; refusal path and held-out classifier run)

Goal: make `tests/test_calibrated_rule.py` pass and keep every other test green. Do not edit tests or protected files.
Never read `eval/rag_test.yaml`, `data/intents/hard*.csv`, `data/intents/outsider*.csv` or `eval/redteam.csv`. Do not
name those files, or `rag_test`, in `src/` or `scripts/` (only `intents.py`/`rag_eval.py` may, as now).

## Rule
`probs = softmax(logits / T)` (use `calibration.softmax`). A row is `out_of_scope`, with score `probs[oos]`, when
`probs[oos] >= oos_threshold`. Otherwise use `apply_fallback(probs, ...)`, exactly as now but on the scaled probabilities.

## `src/tradelens/intent_models.py`
- `apply_calibrated_rule(logits, classes, temperature, oos_threshold, fallback_threshold, fallback_label) -> (labels, scores)`.
- `write_calibration(dir, payload)` writes `tradelens_calibration.json` (sorted keys, indent 2).
- `read_calibration(dir, dataset_sha256) -> dict`.
  - Raise `FileNotFoundError` when the file is missing.
  - Raise `ValueError` when its `dataset_sha256` differs from the argument.
  - Raise `ValueError` when its `seed` differs from `tradelens_meta.json`'s seed in the same directory.
  - Return the dict.
- `IntentClassifier`:
  - add `self.rule = None` in `__init__`;
  - add `set_rule(rule)`, which stores `{"temperature", "oos_threshold"}` and sets `self.refuse_p = oos_threshold`;
  - `predict_batch` uses `apply_calibrated_rule` on the logits when `self.rule` is set, else the current path. Don't
    change `logits_batch`.
- `refuse_p` must not exist as an attribute until `set_rule` is called (use no class attribute; the test checks
  `getattr(clf, "refuse_p", None) is None`).

## `configs/config.yaml`
- Add `apply: true` under `classifier.calibration`. `calibration` is already in `_RUNTIME_ONLY_KEYS`.
- Update that block's comment: the rule is used by the app and the frozen run when `apply` is true.

## `scripts/calibrate_classifier.py`
- For each seed in `classifier.seeds` whose checkpoint exists, fit and write the rule into the checkpoint dir:
  - seed 42 is at `model_dir`;
  - other seeds are at `<model_dir>-seed-<n>`, the same naming as `run_test_eval.py`.
- Write `write_calibration(dir, {temperature, oos_threshold: threshold["threshold"], recall, precision, n_oos,
  dataset_sha256, seed, config_hash, git_commit, ece_raw, ece_temperature})`.
- Keep `artifacts/intents/calibration.json` and `reliability_val.png` for seed 42 exactly as now. Add a
  `"per_seed": [...]` list with each seed's temperature, threshold and ECEs.
- Val only (`load_validation_data`).

## `src/tradelens/llm.py` `make_classifier`
- After the checkpoint check passes and the classifier loads: if `settings["calibration"].get("apply")`, call
  `intent_models.read_calibration(path, digest)` and `classifier.set_rule(...)`.
- Return a predictor that carries `refuse_p`. A bound method can't carry attributes, so return the classifier object
  itself if it is callable: add `IntentClassifier.__call__ = predict`.
- If reading the calibration fails (`OSError`/`ValueError`), keep the uncalibrated classifier. Its name stays
  "fine-tuned DistilBERT"; append " (uncalibrated)" so the app header shows it.

## `src/tradelens/ask.py`
- Layer 1 only: `refuse_p = getattr(self.classify, "refuse_p", None)`. If it is None, use `settings["refuse_p"]`.
- The card-evidence check at line ~253 keeps `settings["refuse_p"]`.

## `scripts/run_test_eval.py` (frozen classifier run; do NOT run it)
- When `classifier.calibration.apply` is true, each FT checkpoint gets the rule via `read_calibration(path,
  dataset_sha256)` + `set_rule(...)` before predicting. A missing or invalid file must raise, because the run must
  score the shipped model.
- Record `summary["calibration_rule"] = {seed: {temperature, oos_threshold}}`, or `None` when `apply` is false.
- The existing `"calibration"` ECE summary and `logits_batch` use stay as they are.

## `scripts/check_calibrated_rule.py` (new, dev and val only)
- For `rule` in `off`, `on`:
  - build the seed-42 classifier, with and without `set_rule` from its calibration file;
  - build the real retriever (`llm.make_retriever(cfg)`);
  - run `ask.Pipeline(cfg, classifier, retrieve_passages, generate=None)` stages on `rag_eval.load_dev_questions(cfg)`.
- Pass the classifier object itself, so `refuse_p` is visible. Wrap the retriever like `ablation.retrieval_refusal_grid`.
- Count:
  - `false_refusals`: answerable questions whose stage has a refusal;
  - `correct_refusals`: unanswerable questions with a refusal;
  - `n_answerable` and `n_unanswerable`;
  - `oos_refusals`: refusals with reason `out_of_scope`.
- Also compute `val_macro_f1` and `val_oos_recall` on `load_validation_data` val rows with `im.metrics`.
- Write `eval/results/calibrated_rule_dev.json` as `{"provenance": {config_hash, git_commit, dev_source}, "rows": [...]}`.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean. Don't run the scripts.
Don't commit.
