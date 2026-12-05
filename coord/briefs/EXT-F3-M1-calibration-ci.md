# Brief: EXT-F3 calibration and EXT-M1 intervals (Tier: CRITICAL, held-out evaluation)

Worktree: `/home/neelsabharwal/projects/tradelens-f3` (branch `feat/ext-f3-m1-calibration-ci`). It has no `.venv`, so use:
- `V=/home/neelsabharwal/projects/tradelens-ai/.venv/bin`
- `PYTHONPATH=$PWD/src nice -n 19 $V/python -m pytest -q -m "not slow" -p no:cacheprovider`

Make `tests/test_calibration_ci.py` pass and keep every other test green. The config keys `classifier.calibration` and
`classifier.significance` exist already. The target is SPEC §1.1 E2, plus the interval rule under that table.

## 1. New `src/tradelens/calibration.py` (numpy/scipy only)
- `softmax(logits, temperature)`: numerically stable.
- `ece(probs, labels, n_bins=10)`:
  - Use equal-width bins on max prob, right-closed (`(lo, hi]`, and the first bin includes 0).
  - Weight `|accuracy − confidence|` by the bin share. Correctness is `argmax == label`, where labels are integer
    indices.
- `reliability_table(probs, labels, n_bins)`: columns `bin, lo, hi, n, confidence, accuracy`, with all bins listed and
  NaN for empty bins.
- `fit_temperature(logits, labels, bounds)`: minimise the mean NLL over `log T` with
  `scipy.optimize.minimize_scalar(method="bounded")` and return T.
- `choose_oos_threshold(probs, labels, classes, target_recall)`: candidates are the unique `p(out_of_scope)` values.
  Return `{"threshold", "recall", "precision", "n_oos"}` for the largest threshold whose recall (flag OOS when
  `p ≥ θ`) is ≥ the target.
- `reliability_plot(path, table_raw, table_temp)`: a matplotlib PNG with the diagonal, raw vs temperature-scaled.

## 2. `src/tradelens/intent_models.py`
- Add `IntentClassifier.logits_batch(texts) -> np.ndarray`, with raw logits batched like `predict_batch`. Don't change
  `predict_batch`.

## 3. New `src/tradelens/significance.py`
- `wilson_interval(k, n, level=0.95)`: the standard Wilson score interval, clipped to [0, 1]. Raise `ValueError` if
  n == 0.
- `bootstrap_macro_f1(gold, pred, labels, n_boot, seed, level=0.95)`:
  - Returns `(point, lo, hi)` using row resampling with `np.random.default_rng(seed)` and percentile bounds.
  - Use sklearn `f1_score(average="macro", labels=labels, zero_division=0)`.
  - It must be deterministic.
- `mcnemar(gold, a, b)`:
  - Returns `{"a_only", "b_only", "p_value"}`, where `a_only` counts rows A got right and B got wrong.
  - Exact two-sided: `scipy.stats.binomtest(min, a_only + b_only, 0.5).pvalue`, or 1.0 when there are no discordant pairs.
- `classifier_intervals(gold, preds_by_model, n_boot, seed, level, reference)`: a DataFrame with exactly the columns in
  the test.
  - Macro-F1 uses the labels present in the gold set, as T2 does.
  - Accuracy and OOS recall use Wilson.
  - McNemar compares each model with `reference`; the reference row gets NaN.

## 4. `scripts/calibrate_classifier.py` (new; val only; Claude runs it, not you)
- Load the seed-42 checkpoint (`cfg["classifier"]["model_dir"]`) and the val split via `intent_models.load_validation_data`.
- Fit T on val logits. Report ECE raw vs temperature-scaled on val, and the val OOS threshold for `oos_target_recall`.
- Write `artifacts/intents/calibration.json` (T, ECE values, threshold, checkpoint path, dataset sha256, config hash,
  git commit) and `artifacts/intents/reliability_val.png`.

## 5. Frozen classifier run (`scripts/run_test_eval.py::_classifier`)
- **Intervals:** the payload adds `"intervals"`: `significance.classifier_intervals(...)` on the hard set (single-label
  rows), with `reference` = the first FT checkpoint name and settings from `classifier.significance`.
  - To do this, keep each model's hard-set predictions from the single batch. Store the full prediction list per model
    inside `predict` wrappers or similar.
  - Each model must still be called exactly once on the combined batch.
- **Calibration:** if `artifacts/intents/calibration.json` exists and its dataset sha256 matches, compute the
  seed-42 checkpoint's hard-set logits with `logits_batch`. Set `summary["calibration"] = {"temperature", "ece_raw",
  "ece_temperature", "n"}` using `calibration.ece(...)` with config `n_bins`. Otherwise set it to None.
- **Targets (`src/tradelens/targets.py`):** `("clf_ece", "Expected calibration error (10 equal-width bins) ≤ 0.10",
  "classifier", …)`. It is True iff `ece_temperature <= 0.10 and ece_temperature < ece_raw`, and None when missing.
- Add `make calibrate` → `scripts/calibrate_classifier.py`.

## Rules
- Pytest only (`-m "not slow"`). Don't load real checkpoints, download models, or set FREEZE=1. Never open the sealed
  files.
- Out of scope: `tests/`, `configs/`, `data/`, `artifacts/`, `coord/`.

## Done
- The full not-slow suite passes.
- `$V/ruff check .` is clean, and `ruff format --check` passes on the changed files.
- Do not commit.
