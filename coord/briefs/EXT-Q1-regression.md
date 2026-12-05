# Brief: EXT-Q1, regression layer (Tier: CRITICAL, look-ahead and the deterministic quant engine)

Worktree: `/home/neelsabharwal/projects/tradelens-q1` (branch `feat/ext-q1-regression`). It has no `.venv`, so use:
- `V=/home/neelsabharwal/projects/tradelens-ai/.venv/bin`
- `PYTHONPATH=$PWD/src nice -n 19 $V/python -m pytest -q -m "not slow" -p no:cacheprovider`

Make `tests/test_regression.py` pass and keep every other test green. `configs/config.yaml` already has the `regression:`
block. SPEC §1.1 E4/E5 and `coord/DECISIONS.md` (last entry) give the intent. This is a historical fit only.

## 1. New `src/tradelens/regression.py`
- `regression_features(df, cfg)`: one symbol in bar order, with the same index as `df`.
  - Columns are `cfg["regression"]["features"]` plus `persistence`.
  - `f1..f5` come from `regimes.regime_features`. `r1` is the log return at t, and `abs_r1` is its absolute value.
  - `persistence` is the log of the realised vol over the last `horizon_h` bars (t-h+1..t). Missing bars give NaN.
  - Use bars ≤ t only.
- `regression_frame(klines, cfg)`: per symbol, returns
  `symbol, open_time, split, <features>, persistence, y_vol, y_dir`.
  - `y_vol` is the log of sqrt(Σ r² over t+1..t+h).
  - `y_dir = int(r_{t+1} > 0)`.
  - Drop a row when any of these hold:
    - any value is non-finite;
    - the split is not train/val/test;
    - a bar in t+1..t+h is missing, absent, or in another split than t.
- `fit_vol_models(frame, cfg)` returns `{(symbol, model): {"pipeline": Pipeline([StandardScaler, est]), "alpha": float|None}}`
  for every model in `vol_models`, per symbol.
  - Fit on train rows only.
  - ridge/lasso: pick `alpha` from `alphas` by val RMSE; ties go to the first.
  - ols: `alpha` is None.
  - Deterministic: lasso `random_state`, sorted symbol order.
- `vol_table(frame, fits, cfg, splits)` returns the columns `symbol, split, model, n, rmse, mae, r2`.
  - `model` covers `persistence` and each fitted model.
  - The persistence values are the `persistence` column.
- `fit_direction(frame, cfg)` returns `{symbol: {"pipeline": Pipeline([StandardScaler, LogisticRegression]), "C": float}}`.
  - Fit on train only, and pick C from `direction_C` by val AUC.
- `block_bootstrap_auc(y, score, block_h, n, seed)` returns `(auc, lo, hi)`.
  - Use a moving-block bootstrap: contiguous blocks of `block_h`, drawn with replacement until length ≥ len(y), then
    truncated.
  - `lo`/`hi` are the 2.5 %/97.5 % percentiles. Skip a resample that has a single class.
  - Use `np.random.default_rng(seed)`.
- `direction_table(frame, fits, cfg, splits)` returns `symbol, split, model ("logistic"), n, auc, auc_lo, auc_hi, base_rate, C`.
- `run_regression(cfg, splits=None)`:
  - `splits = guard.check_splits(splits or cfg["regression"]["splits"])` comes before any I/O, so a sealed split
    creates nothing.
  - Then `guard.load_klines(cfg, splits)` and build the frame. Fit on the frame's train/val rows; rows of later splits
    are never used for fitting.
  - Write to `cfg["regression"]["dir"]`:
    - `vol.parquet` and `direction.parquet` (requested splits only);
    - `coefficients.parquet` (`symbol, model, feature, coef, penalty`);
    - `model.json` (`config_hash`, `git_commit`, `seed`, `splits`, `alphas` and `C` chosen per symbol, `n_rows` per split).
  - Parquets must be byte-identical across runs. Follow how `regimes.run_regimes` writes; use the same writer or
    approach.
  - Return `{"dir": Path, "summary": {symbol: {"split", "ridge_rmse", "persistence_rmse", "auc", "auc_lo", "auc_hi"}}}`
    for the last requested split.
- No "predict"/"forecast" wording in any written value or key. Use "fitted" or similar. sklearn's `.predict()` method
  calls are fine in code.

## 2. Frozen run, targets, report tables
- `scripts/run_test_eval.py`:
  - `archive_cfg` also archives `regression` (its `dir`).
  - `_quant` calls `regression.run_regression(cfg, ["test"])` and returns `"regression_dir"`, plus `summary["regression"]`
    (the summary dict).
- `src/tradelens/targets.py`: add two `_DEFINITIONS`, source `"quant"`, that read `summary["regression"]`. Missing →
  None (pending).
  - `reg_vol_vs_persistence`, spec text `RMSE lower than the persistence baseline`: True iff every symbol has
    `ridge_rmse < persistence_rmse`.
  - `reg_direction_auc`, spec text `ROC AUC ≥ 0.52 for both symbols`: True iff every symbol has `auc >= 0.52`.
  - Both texts are in SPEC §1, and `tests/test_m8_reports.py` checks that.
- `scripts/build_report_tables.py`: add `regression_vol` and `regression_direction` tables (csv + md) from
  `cfg["regression"]["dir"]`, following the existing pattern. Skip them quietly when the files don't exist.
- Add a `make regression` target running `scripts/run_regression.py`, a new thin script that calls `run_regression(cfg)`
  and prints the summary.
- Don't import the regression module from `app/` or `ask.py`/`app_ui.py`.

## Rules
- Pytest only (`-m "not slow"`). Don't run the real-data script, never set FREEZE=1, and never touch the test split,
  `eval/rag_test.yaml` or `data/intents/hard*`/`outsider*`.
- Out of scope: `tests/`, `configs/`, `data/`, `artifacts/`, `coord/`.

## Done
- The full not-slow suite passes.
- `$V/ruff check .` is clean, and `ruff format --check` passes on the changed files.
- Do not commit.
