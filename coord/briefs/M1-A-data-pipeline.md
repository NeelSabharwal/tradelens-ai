# Codex brief M1-A — data pipeline (T1.1 loader, T1.3, T1.4, T1.5) — Tier: CRITICAL

Use the strongest model and highest effort. Read first: `CLAUDE.md` (Project rules), `coord/SPEC.md` §6 and AC1.2–AC1.8, `docs/research/02_data_and_source_register.md` Part A (A1–A4), `coord/DECISIONS.md` (entries "Missing-hour rows", "Data-quality failures"), `configs/config.yaml`.

## Goal
Implement the Binance Vision download + dataset build + data-quality report so that the tests below pass.

## Done = these pass, lint clean
`.venv/bin/python -m pytest -q tests/test_config.py tests/test_download.py tests/test_dataset.py tests/test_quality.py` and `.venv/bin/ruff check .` (line length 120). Do NOT edit any file under `tests/` or `configs/config.yaml`; if a test looks wrong, stop and say why.

## Files in scope (create)
- `src/tradelens/__init__.py`
- `src/tradelens/config.py`: `DEFAULT_CONFIG_PATH` (repo-root `configs/config.yaml`, resolved relative to the package, also overridable by env `TRADELENS_CONFIG`), `load_config(path=None) -> dict`, `config_hash(cfg) -> str` (sha256 hex of canonical JSON, `sort_keys=True`), `git_commit() -> str` (short-circuit to `"unknown"` if git is unavailable; append `-dirty` if the tree is dirty is NOT wanted — just the HEAD sha).
- `src/tradelens/data.py`:
  - constants `HOUR_MS = 3_600_000`, `KLINE_COLUMNS` (12 names: open_time, open, high, low, close, volume, close_time, quote_asset_volume, number_of_trades, taker_buy_base, taker_buy_quote, ignore), `PROCESSED_COLUMNS` = `symbol, open_time, open, high, low, close, volume, close_time, quote_asset_volume, number_of_trades, taker_buy_base, taker_buy_quote, missing, split` (exact order).
  - `ChecksumError(Exception)`; `month_range(start, end)`; `kline_url(base_url, symbol, interval, month)`; `checksum_url(...)`; `sha256_file(path)`; `read_checksum(path)` (first token of the file); `verify_checksum(zip_path, checksum_path)` raises `ChecksumError` on mismatch.
  - `download_month(symbol, month, data_cfg, raw_dir, session=None, sleep=time.sleep) -> Path`: files go to `raw_dir/<SYMBOL>/<SYMBOL>-<interval>-<YYYY-MM>.zip` (+ `.CHECKSUM`). If both exist and verify → return without any HTTP call. Otherwise GET checksum and zip with `session.get(url, timeout=data_cfg["download"]["timeout_s"])` (default session: `requests.Session` with the config User-Agent), `raise_for_status()`, retry up to `retries` times on any exception with `sleep(backoff_s * 2**attempt)` (strictly increasing). Write via a temp file then rename. After download verify; on mismatch delete the zip (and its checksum) and raise `ChecksumError` — a bad zip must never remain at the zip path. No API keys, no listing scrape.
  - `download_all(cfg, session=None) -> list[Path]` over symbols × `month_range(start_month, end_month)`.
  - `normalise_time_ms(values) -> np.ndarray[int64]`: values ≥ 1e14 are µs → integer-divide by 1000; ms unchanged (doc 02 §A2: µs from 2025-01-01).
  - `rows_to_frame(rows, symbol) -> DataFrame`: list of 12-value rows → typed frame with KLINE_COLUMNS minus `ignore`, plus `symbol`; open_time/close_time normalised to int64 ms; prices/volumes float64; number_of_trades int64.
  - `read_kline_zip(path, symbol) -> DataFrame`: same output as `rows_to_frame` from the single headerless CSV in the zip (if the first row is a header, skip it).
  - `reindex_hourly(df, start_ms, end_ms) -> DataFrame` (one symbol): drop duplicate open_time keeping first; reindex to every hour in [start_ms, end_ms]; `missing=True` on inserted rows with NaN float fields, `number_of_trades` nullable `Int64` `<NA>`, `close_time = open_time + HOUR_MS - 1`, `symbol` filled. **Never forward-fill.**
  - `assign_split(open_time_ms: Series, splits: dict) -> Series[str]`: inclusive UTC calendar dates from config; a bar belongs to the split containing its open_time; any row outside every split → `ValueError`.
  - `build_klines(raw_frames: dict[str, DataFrame], cfg) -> DataFrame`: grid from `start_month` 00:00 UTC to the last hour of `end_month`; same index for every symbol; `split` column; columns = PROCESSED_COLUMNS; sorted by symbol, open_time; reset index. Deterministic.
  - `write_parquet(df, path, cfg)`: pyarrow, schema metadata `tradelens.config_hash`, `tradelens.git_commit`; deterministic output for the same df.
- `src/tradelens/quality.py`: `CheckResult` dataclass (`name, symbol, passed: bool, value, details: list[str], failing: bool` — `failing` means the check can fail the build). `run_quality_checks(raw_frames, processed, cfg, checksums_verified: int | None = None) -> list[CheckResult]`, `failures(results, exceptions) -> list[CheckResult]` (failing checks that did not pass and are not listed in exceptions by `check`+`symbol`), `render_report(results, cfg) -> str` (markdown: a summary table per symbol + sections; timestamps printed as `YYYY-MM-DD HH:MM` UTC).
  - Check names (use exactly): informational `rows`, `duplicates` (count in the raw frame), `missing_hours`, `gaps` (details = one line per contiguous missing run longer than 1 hour, with start, end and length), `outliers` (|log-return| > `quality.outlier_abs_log_return`, computed on consecutive non-missing bars only; details list the bars; kept in the data), `first_timestamp`, `last_timestamp`; failing `hour_aligned` (open_time % HOUR_MS == 0), `ohlc` (low ≤ min(open, close) ≤ max(open, close) ≤ high on non-missing rows), `volume_nonneg`, `taker_le_volume`; plus one `cross_asset_alignment` result with `symbol="ALL"` (failing) and, when `checksums_verified` is given, `checksum` with `symbol="ALL"`.
- `scripts/download_binance.py`: CLI, loads config, calls `download_all`, prints counts. Exit non-zero on `ChecksumError`.
- `scripts/build_dataset.py`: verifies every zip against its `.CHECKSUM` (abort on mismatch), reads all months per symbol, `build_klines`, `run_quality_checks`, writes the parquet to `data.processed_path` and the report to `data.quality_report_path` (report header records config hash, git commit, generation inputs; **no wall-clock timestamp** so reruns are byte-identical), prints a short summary, exits 1 if `failures(...)` is non-empty (after writing the report).
  Scripts must be thin and import from `tradelens`; they must run as `.venv/bin/python scripts/x.py` from the repo root.

## Out of scope (do not touch)
`tests/`, `configs/`, `coord/`, `docs/`, `CLAUDE.md`, `Makefile`, `pyproject.toml`, `requirements.txt`, `.github/`, `space_smoke/`, `data/processed/DATA_LICENSE.md`. No new dependencies (installed: pandas 3.1, numpy 2.5, pyarrow 26, requests, pyyaml). No network access needed; do not run the real download.

## Constraints
- No magic numbers in `src/` beyond `HOUR_MS` and the µs threshold; all settings from config.
- No look-ahead / no forward-fill anywhere. Simple, readable, typed functions; short docstrings.
- No profitability or advice wording anywhere.
