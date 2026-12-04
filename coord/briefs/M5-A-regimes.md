# Codex brief M5-A: market regimes (T5.1–T5.4). Tier: CRITICAL (look-ahead, train-only fitting)

Use the strongest model at the highest effort.

Read first:
- `CLAUDE.md` (No look-ahead)
- `coord/SPEC.md` AC5.1–AC5.5
- `docs/research/03_architecture_methods_deployment.md` §3.5–§3.6
- `configs/config.yaml` (`regimes`, `backtest`, `results`)
- `src/tradelens/{guard,features,patterns,backtest,results}.py`
- `tests/test_regimes.py`

## Files
**Create:** `src/tradelens/regimes.py`, `scripts/run_regimes.py`, and a Makefile target `regimes`.
**Out of scope:** `tests/`, `configs/`.

## Interface: `src/tradelens/regimes.py`
- `regime_features(df, cfg) -> DataFrame[f1..f5]` for one symbol, same index as `df`, backward-only. With `w = cfg["regimes"]["windows"]` and log returns `r`:
  - `f1 = ln(P_t / P_{t-ret_h})`.
  - `f2 = ln(sqrt(sum_{i<rv_h} r_{t-i}^2))`.
  - `f3 = ln(RV_{rv_h} / (RV_{rv_long_h} * sqrt(rv_h / rv_long_h)))`.
  - `f4 = |P_t - P_{t-er_h}| / sum_{i<er_h} |P_{t-i} - P_{t-i-1}|`, giving 0 if the denominator is 0.
  - `f5 = ln(qv_{relvol_h}(t) / median(qv_{relvol_h} over the relvol_median_h hours ending at t, inclusive))`, where `qv_h` is the rolling sum of `quote_asset_volume`.
  - A window that contains a missing bar gives NaN (reuse `features.window_unavailable` / NaN propagation). Never fill.
- `RegimeModel` (dataclass), built by `fit_regime_model(X_train, k, cfg)`:
  - `bounds = (q01, q99)`: arrays of TRAIN quantiles (`cfg.regimes.winsor`);
  - `scaler`: `StandardScaler` fit on clipped train;
  - `kmeans`: `KMeans(n_clusters=k, n_init=cfg n_init, random_state=cfg random_state)` fit on scaled train.
  - Methods: `transform(X)` = clip to bounds, then `scaler.transform`; `predict(X)` = `kmeans.predict(transform(X))`. Never refit.
- `median_run_length(labels) -> float`: the median length of consecutive runs (`np.median`).
- `k_selection_table(X_train, labels_symbol_ignored, cfg) -> DataFrame`. The second argument is reserved; ignore it (the tests pass zeros). For each K in `k_range` (inclusive):
  - `inertia`;
  - `silhouette` (on a seeded sample of `silhouette_sample` rows);
  - `davies_bouldin`, `calinski_harabasz`;
  - `ari_bootstrap`: the mean ARI between the full fit's labels and each of `bootstrap_ari.n` fits on bootstrap resamples (seeded), all scored by predicting the full train set;
  - `min_share`: the smallest cluster share;
  - `median_run_h`: computed per symbol on time-ordered rows, then the minimum over symbols when a `symbol` column is available, else over all rows;
  - `passes` = `ari_bootstrap >= bootstrap_ari.min and min_share >= min_share and median_run_h >= min_median_run_h`.
- `choose_k(table, cfg)`: among `passes` rows, take the best silhouette `s*`, then return the smallest K with `silhouette >= s* - silhouette_tol`. Raise `ValueError` if none pass.
- `name_regimes(centroids_original_units: DataFrame[f1..f5], train_median_f2) -> list[str]`: rule-based and descriptive, e.g.
  - direction from f1: up / down / flat, using ±0.02;
  - calm vs volatile from f2 vs the train median;
  - trending vs choppy from f4 (≥ 0.3 trending).
  - Make the names unique by appending " (2)" etc. Never use words like "predict", "buy" or "sell".
- `per_regime_table(df, w, regime, split, cfg, cost_bps) -> DataFrame`. Here `w` is the position held during each bar (`w_t` applies to bar t's return), and `regime` is the label at t.
  - Bar t's net return is `R_t = w_t * simple_ret_t - cost * |w_t - w_{t-1}|`. It is attributed to `regime_{t-1}`: the regime known at the decision time for bar t.
  - Only bars of `split` with a valid previous regime count.
  - Columns: `regime, hours, exposure (mean w), mean_return, sharpe (8,760 h annualised), hit_rate (R>0 among exposed hours), bh_mean_return (simple return in the same hours), ci_low, ci_high` (circular block bootstrap of the mean, `cfg.regimes.ci`, seeded).
- `run_regimes(cfg, splits=None) -> dict`:
  - default `splits = cfg.backtest.splits`;
  - call `guard.check_splits(splits)` FIRST, then `guard.load_klines(cfg, splits)`;
  - compute features per symbol and pool both symbols. Fitting uses train rows with complete features only.
  - Build the K table, choose K, refit the final model (fixed seed) and predict every split.
  - Centroids are inverse-transformed to original units and named.
  - PCA (2 components) is fit on scaled train.
  - Per-regime tables use the val-selected parameters from `results/selection.json` (P1–P3 × symbol), signals from `patterns`, `backtest.positions`, at `backtest.base_cost_bps`.
  - Write to `cfg.regimes.dir`:
    - `k_selection.parquet`;
    - `centroids.parquet` (k, name, f1..f5 original units, share_train);
    - `pca_loadings.parquet`;
    - `regime_share.parquet` (split, regime, name, share);
    - `per_regime.parquet` (pattern, params_id, symbol, split, regime, name + table columns);
    - `labels.parquet` (symbol, open_time, split, regime);
    - `model.json` (config_hash, git_commit, seed, k, n_train_rows, names, bounds, scaler mean/scale, centroids);
    - `pca.png` (Agg, deterministic).
  - Parquet and JSON outputs must be byte-identical on rerun. Train/val outputs must not change when test prices change (test).
- `scripts/run_regimes.py`: exit 2 on `SealedSplitError`. Add `--splits`, as in `run_results.py`.

## Done
- `.venv/bin/python -m pytest -q tests/test_regimes.py` passes, then the full suite (`-m "not slow"`; `tests/test_cards.py` is M5-B and may fail).
- `ruff check .` is clean; `ruff format --check` passes on new files.
- Do not commit. Do not run `make regimes` on real data (I will).
