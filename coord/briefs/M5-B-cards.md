# Codex brief M5-B: TL-RESULTS cards (T5.5). Tier: CRITICAL (no invented numbers, wording)

Use the strongest model at the highest effort.

Read first:
- `CLAUDE.md` ("The LLM never computes numbers", "No profitability, forecast or advice language")
- `coord/SPEC.md` AC5.6–AC5.7
- `docs/research/03_architecture_methods_deployment.md` §3.4 (language rule) and §5.6 (card block format)
- `configs/config.yaml` (`cards`)
- `src/tradelens/results.py`, `src/tradelens/regimes.py`
- `tests/test_cards.py`

## Files
**Create:** `src/tradelens/cards.py`, `scripts/build_cards.py`, and a Makefile target `cards`.

## `cards.py`
- `forbidden_phrases(text, cfg) -> list[str]`: case-insensitive matches of `cfg.cards.forbidden`, in config order.
- `build_cards(cfg, splits=None) -> {"cards": [ids], "dir": path}`:
  - default `splits = cfg.backtest.splits`; call `guard.check_splits(splits)` FIRST;
  - read only the tables: `results/{backtests,baselines,random_timing,events}.parquet`, `results/selection.json` and `regimes/{per_regime,regime_share,centroids}.parquet`.
- Cards to write:
  - one card per pattern (P1 = `p1_sma_cross`, P2 = `p2_zscore`, P3 = `p3_donchian`) and split: `TL-RESULTS-<P>-<SPLIT>.md`;
  - one `TL-RESULTS-REGIMES-<SPLIT>.md` per split.
- Pattern card layout, plain text:
  - Line 1: `[TL-RESULTS-P1-VAL] (TradeLens results, <split> <start year>)`.
  - Then these lines:
    - `Split: <split>`
    - `Period: <start> to <end>` (dates from `cfg.splits`)
    - `Costs: <cards.cost_bps> bps per side`
    - `Baseline: buy-and-hold and random timing (same trades and exposure)`
    - `Hours: <n_hours>`
  - Then, per symbol, using the val-selected parameters (`selection.json`) at `cost_bps`:
    - params;
    - cumulative return %, Sharpe, max drawdown %, trades, exposure %;
    - buy-and-hold cumulative return % and Sharpe in the same split;
    - the random-timing Sharpe percentile;
    - the event-study mean forward return % at h = 24 with n, or "too few events (n < 30)".
  - End with one neutral sentence, e.g. "Descriptive results for this period after costs; past behaviour does not indicate future results."
- Regimes card: K, each regime's name and share per split, and the per-regime table rows for the selected P1–P3 per symbol (mean return %, Sharpe, hours, 95 % CI), with the same header lines.
- **Number formatting (test-enforced):**
  - ratios (Sharpe, p-values): `f"{v:.2f}"`;
  - fractions shown as percentages (returns, drawdown, exposure, share, hit rate, CI): `f"{v*100:.1f}"` followed by ` %`;
  - counts: `str(int(v))`.
  - Every number in a card must be one of those renderings of a value in the source tables, or a date, the cost in bps, the CI level or a parameter value. Do not compute new numbers (no differences or ratios).
- No forbidden phrase anywhere. Output must be byte-identical on rerun.
- Also write `cards/index.json` with the ids and provenance (config hash, git commit, source file sha256s).

## Done
- `pytest -q tests/test_cards.py tests/test_regimes.py`, then the full suite (`-m "not slow"`).
- `ruff check .` is clean; `ruff format --check` passes on new files.
- Do not commit. Do not run on real data.
