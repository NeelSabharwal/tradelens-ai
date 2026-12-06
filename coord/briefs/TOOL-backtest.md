# Brief: live backtest tool (Tier: CRITICAL — quant engine, look-ahead, sealed test split, no invented numbers)

Goal: make `tests/test_backtest_tool.py` pass and keep every other test green. Don't edit tests, `coord/SPEC.md`,
`eval/tool_dev.yaml` or protected files. Never open `eval/rag_test.yaml`, `data/intents/hard*.csv`,
`data/intents/outsider*.csv` or `eval/redteam.csv`, and never name them or `rag_test` in `src/` or `scripts/`. No
profitability, advice or forecast wording (`cards.forbidden`). Don't run build scripts; don't commit.
Reuse the engine; don't re-implement it: `patterns.signal`, `backtest.positions`, `backtest.bar_returns`,
`backtest.evaluate_split_positions`, `backtest.validate_bars`, `guard`, `cards._percent/_ratio`.

## Config (`configs/config.yaml`, new top-level block after `ask:`)
```yaml
tool:                        # live backtest tool (owner, 6 Dec 2026); deterministic engine, LLM only explains
  enabled: true
  data_path: artifacts/app/tool_klines.parquet   # warmup/train/val bars only (scripts/build_tool_data.py)
  min_start: "2021-01-01"    # = splits.train.start; warm-up bars are history only
  max_end: "2024-12-31"      # 2025 is the sealed test split; opening it needs FREEZE=1 and the owner, after the quant test run
```

## `src/tradelens/tool.py` (new)
- `ToolRequest` (frozen dataclass: `pattern`, `symbols: tuple[str, ...]`, `start`, `end` as `YYYY-MM-DD`, `label`).
- `ToolRefusal` (frozen dataclass: `reason`, `message`). `REFUSALS: dict[reason, message]` for `unsupported_symbol`,
  `sealed_period`, `out_of_range`, `unavailable`. Messages are short, neutral and contain no digits except "2025".
- `parse_request(question, cfg) -> ToolRequest | ToolRefusal | None`. Deterministic regexes, case-insensitive, word
  boundaries:
  - Pattern (exactly one family must match, else None):
    - p1_sma_cross: trend following, trend-following, trend, moving average, moving-average, sma, crossover, momentum;
    - p2_zscore: mean reversion, mean-reversion, z-score, zscore;
    - p3_donchian: breakout, break-out, donchian, channel.
  - Period (none found → None), checked in this order:
    1. ISO range `YYYY-MM-DD (to|and|until|through|-|–) YYYY-MM-DD` → label "`start` to `end`";
    2. quarter `Q[1-4] YYYY` → label "Q2 2024";
    3. month name or 3-letter abbreviation + year → whole month, label "March 2023";
    4. years (`19xx`/`20xx`), one or several ("from 2021 to 2022", "between 2021 and 2023", "2021-2022") → first day
       of the smallest to last day of the largest; label "2023" or "2021 to 2022".
  - Symbols: `\b(btc|bitcoin|xbt)\b` → BTCUSDT; `\b(eth|ether|ethereum)\b` → ETHUSDT; both or neither → both, in
    the order (BTCUSDT, ETHUSDT). Another coin from a fixed list (sol, solana, doge, dogecoin, xrp, ripple, ada,
    cardano, bnb, ltc, litecoin, polkadot, avax, avalanche, shib, tron, trx) → `unsupported_symbol`, even when BTC or
    ETH is also named.
  - Bounds, in this order:
    - overlaps the test split dates (`splits.test`) and not (`guard.is_frozen()` and `end <= tool.max_end`) →
      `sealed_period`;
    - `start < tool.min_start` or `end > tool.max_end` → `out_of_range` (2019, 2027 …).
- `run(request, klines, cfg, selection) -> dict[symbol, dict]`, per requested symbol:
  - rows of that symbol with `open_time <= end` (23:00 UTC of the end day), sorted, index reset; `validate_bars`;
  - if any kept row in the period has `split == "test"`, or the period overlaps the test dates, call
    `guard.require_frozen("Split 'test'")` first (it raises `SealedSplitError`, whose message says "sealed");
  - params from `selection["selected"]` for (pattern, symbol): parse `params_id` ("n_fast=24,n_slow=96",
    "n=24,k=2.5") into ints/floats;
  - `signal = patterns.signal(df, pattern, params, cfg)`; `w = positions(signal)` and `ret = bar_returns(close)`
    restricted to the period rows; strategy = `evaluate_split_positions(w, ret, cfg["backtest"]["base_cost_bps"],
    cfg).metrics`; buy-and-hold = the same with `w = 1.0` (pays the entry cost, like `baselines.buy_and_hold`);
  - no rows in the period → `ValueError`;
  - returns `{"params": params_id, "n_hours": int, "strategy": metrics, "buy_and_hold": metrics}`. Plain Python
    values, so equal inputs give `==` results.
- `card(request, results, cfg) -> (card_id, text)`:
  - `card_id = f"TL-TOOL-P{1|2|3}-{start}-{end}"`;
  - text lines:
    - `[card_id] (TradeLens backtest, <label>)`
    - `Request: <P1 trend (SMA cross) | P2 mean reversion (z-score) | P3 breakout (Donchian)> on <symbols>, <label>`
    - `Period: <start> to <end>`
    - `Costs: <base_cost_bps> bps per side`
    - `Baseline: buy-and-hold over the same hours`
    - `Method: decided at the close of each hour and applied to the next bar; parameters selected on <selection
      split>; historical results, not a forecast.`
    - then per symbol: blank line, the symbol, `Params (selected on val): <params_id>`, `Hours: <n>`,
      `Cumulative return: <_percent>`, `Sharpe: <_ratio>`, `Max drawdown: <_percent>`, `Trades: <int>`,
      `Exposure: <_percent>`, `Buy-and-hold: cumulative return <_percent>, Sharpe <_ratio>, max drawdown <_percent>`.
- `_load_selection(cfg)` reads `<results.dir>/selection.json`.
- `make_tool(cfg) -> Callable[[str], ToolRefusal | tuple[str, str] | None] | None`:
  - None when `tool.enabled` is false or `data_path` (relative to the repo root, as elsewhere) is missing;
  - otherwise it loads the bars and the selection once and returns `run_tool(question)`. `parse_request` gives None
    or a refusal → return it; a request → `card(request, run(...))`. Any exception in `run` → log it with
    `ask.log_exception` and return `ToolRefusal("unavailable", REFUSALS["unavailable"])`.

## `src/tradelens/ask.py`
- `Pipeline.__init__(..., tool=None)` as a keyword, stored as `self.tool`. `Stage` gains `message: str | None = None`.
- In `stage()`, after layer 1 and before retrieval: if `self.tool`, call it.
  - A `ToolRefusal` → `Stage(question, intent, confidence, refusal=f"tool_{reason}", message=message)`.
    `_finish_text` returns `("refused", stage.message, stage.refusal)` for refusals starting with `tool_`.
  - A card → retrieval runs as usual (an exception gives `hits = []`, not a refusal). Keep only hits with
    `score >= tau` (all hits when `tau` is None). Skip the τ / no-match refusal. Use `cards = {card_id: text}` (no
    intent cards), then the usual extractive or generate path.
  - None → the current path, unchanged.
- Nothing else changes; a Pipeline without `tool` behaves exactly as now.

## Wiring
- `app_ui.make_app_pipeline`, both pipelines in `app/app.py`, and the RAG pipeline in `scripts/run_test_eval.py`
  pass `tool=tool.make_tool(cfg)` (`CFG` in app.py).
- `scripts/build_tool_data.py` (new):
  - `guard.load_klines(cfg, ["warmup", "train", "val"])`;
  - keep `open_time <=` the last hour of `tool.max_end` and the columns symbol, open_time, open, high, low, close,
    missing, split;
  - write `tool.data_path` and a provenance JSON next to it (config hash, git commit, row counts).
  - Don't write the literal `"test"` in this script.
- `scripts/build_space.py`: add `cfg["tool"]["data_path"]` to `prepared`. `check_no_sealed_rows` also rejects an
  integer `open_time` column (ms) with any value ≥ the test start, with a message containing "sealed".

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean.
