# Brief: EXT-Q2, regimes v2 (Tier: CRITICAL, train-only fitting)

Worktree: `/home/neelsabharwal/projects/tradelens-q2` (branch `feat/ext-q2-regimes-v2`). It has no `.venv`, so use:
- `V=/home/neelsabharwal/projects/tradelens-ai/.venv/bin`
- `PYTHONPATH=$PWD/src nice -n 19 $V/python -m pytest -q -m "not slow" -p no:cacheprovider`

`umap-learn==0.6.0` is installed in the venv already. Add that pin to `requirements.txt`.

Make `tests/test_regimes_v2.py` pass and keep every other test green. The config already has the `regimes_v2:` block.
The target is SPEC §1.1 E6.

## 1. New `src/tradelens/regimes_v2.py`
- `scree_table(X)` returns `component (PC1..), explained_variance_ratio, cumulative` from a full PCA.
- `fit_method(name, X, k, cfg)` returns an object with `.assign(X) -> int labels`, `.n_fit`, `.labels_` (fit rows),
  and `.centroids`.
  - `kmeans`: `KMeans(k, n_init=cfg["regimes"]["n_init"], random_state)` on all rows.
  - `gmm`: `GaussianMixture(k, covariance_type="full", random_state, n_init=2)` on all rows; `.assign` uses `predict`.
  - `ward`: `AgglomerativeClustering(k, linkage="ward")` on a seeded subsample of `min(fit_sample, n)` rows.
  - `hdbscan`: `sklearn.cluster.HDBSCAN(min_cluster_size=…)` on the same subsample. Clusters are the non-noise labels,
    and HDBSCAN picks its own count.
  - Ward and HDBSCAN assign every row, noise included, to the nearest centroid of the fit clusters.
  - The subsample uses `np.random.default_rng(cfg["regimes"]["random_state"])`. Wrap fits in
    `threadpool_limits(limits=1)`, as in `regimes.py`, so they are deterministic.
- `compare_methods(X, k, cfg)` returns one row per configured method, in config order:
  `method, n_clusters, silhouette (seeded sample of silhouette_sample), davies_bouldin, ari_bootstrap, min_share, noise_share, eligible`.
  - `ari_bootstrap`: for each of `bootstrap.n` resamples (rng seeded with `bootstrap.seed`), refit on X[resample] and
    take the ARI of `.assign(X)` against the full fit's `.assign(X)`. The value is the mean.
  - `eligible` = `ari_bootstrap >= min_ari`, `min_share >= cfg["regimes"]["min_share"]` and `n_clusters >= 2`.
  - A method that fails (for example, HDBSCAN finds fewer than 2 clusters) gets a row with NaN scores and
    `eligible=False`; it does not raise.
- `choose_method(table, cfg)`:
  - Among eligible rows, take the best silhouette. Keep the rows within `cfg["regimes"]["silhouette_tol"]` of it, and
    pick the first in method order.
  - If no row is eligible, use `"kmeans"`.
- `run_regimes_v2(cfg, splits=None, k=None)`:
  - Call `guard.check_splits(splits or cfg["backtest"]["splits"])` first, so a sealed split creates nothing.
  - Then `guard.load_klines`, and build features with `regimes.regime_features` per symbol, as `run_regimes` does.
  - Train = complete train rows. Preprocess with `regimes.fit_regime_model(train, k, cfg).transform`: bounds and scaler
    fitted on train.
  - If `k is None`, set `k = regimes.choose_k(regimes.k_selection_table(train, None, cfg), cfg)`.
  - Build the methods table and choose a method on train only. Fit the chosen method on train.
  - Write to `cfg["regimes_v2"]["dir"]`:
    - `methods.parquet`;
    - `scree.parquet`;
    - `loadings.parquet` (PCA components × features);
    - `split_scores.parquet` (`split, method, n, silhouette, davies_bouldin`), one row per requested split, using the
      train-fit chosen model's `assign` on that split's complete rows;
    - `model.json` (`config_hash`, `git_commit`, `seed`, `k`, `method`, `n_train_rows`, the methods table as records);
    - with `umap.enabled`, `embedding.png`: PCA-2D next to UMAP-2D of a seeded train sample, coloured by the chosen
      labels. UMAP is imported lazily inside that branch only.
  - Parquets must be byte-identical across runs. Use the same writing and publishing approach as
    `regimes.run_regimes` (`pq.write_table` with provenance metadata, `results._publish`).
  - Return `{"dir": Path, "k": k, "summary": {"method", "ari_bootstrap", "silhouette", "split"}}`. `silhouette` and
    `split` come from the last requested split.
- Add a thin `scripts/run_regimes_v2.py` and a `make regimes-v2` target.

## 2. Frozen run, targets, report tables
- `scripts/run_test_eval.py::_quant`, after `regimes.run_regimes`:
  - call `regimes_v2.run_regimes_v2(cfg, ["test"], k=regime_output["k"])`;
  - archive `regimes_v2` in `archive_cfg`;
  - add `"regimes_v2_dir"` and `summary["regimes_v2"]`.
- `src/tradelens/targets.py`: source `"quant"`, reading `summary["regimes_v2"]`; missing → None.
  - `regimes_v2_stability`, spec text `Mean bootstrap adjusted Rand index ≥ 0.70`: `ari_bootstrap >= 0.70`.
  - `regimes_v2_test_silhouette`, spec text `Silhouette ≥ 0.10 on the 2025 test split`: `silhouette >= 0.10`.
- `scripts/build_report_tables.py`: add `regimes_v2_methods` and `regimes_v2_scree` tables (skip if absent), following
  the existing pattern.

## Rules
- Pytest only (`-m "not slow"`). Don't run on real data, never set FREEZE=1, and never touch the test split or the
  sealed files.
- Out of scope: `tests/`, `configs/`, `data/`, `artifacts/`, `coord/`.

## Done
- The full not-slow suite passes.
- `$V/ruff check .` is clean, and `ruff format --check` passes on the changed files.
- Do not commit.
