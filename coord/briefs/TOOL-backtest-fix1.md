# Brief: backtest tool, fix round 1 (Tier: CRITICAL). Findings from the adversarial review.

Make every test in `tests/test_backtest_tool.py` pass (new section "review round 1") and keep everything else green.
Same rules as `coord/briefs/TOOL-backtest.md`: don't edit tests, SPEC or protected files, don't run scripts, don't
commit.

## 1. No selection look-ahead (`tool.py`)
- `params_for(request, symbol, cfg, selection) -> (params_id, how)`.
  - `how == "selected"` (the `selection.json` params) only when `request.end >= cfg["splits"][selection_split]["end"]`,
    i.e. every bar used for selection is at or before the period end.
  - Otherwise `how == "default"`: the pattern's **first grid point** from `patterns.grid(cfg)`, formatted with
    `patterns.params_id`.
- `run` uses it, and each result gets `"params_how": how`.
- Card line per symbol:
  - selected → `Params (selected on val <start> to <end>, in-sample for this period): <id>`;
  - default → `Params (fixed default, first grid point; the val selection uses data after this period): <id>`.
  - Use the selection split's dates from config.
- The method line drops "parameters selected on val".

## 2. Periods span every date (`tool._period`)
- Collect **all** date mentions:
  - ISO dates (a single ISO date is one day);
  - quarters;
  - month + year;
  - bare years that are not part of an ISO date, quarter or month match.
- The period is the min start to the max end.
- Label: the single match's label when there is one match; otherwise `"<start> to <end>"`.
- Compile the date regexes with `re.ASCII` (plus `re.I`). Month lookup must never raise: anything not in the table is
  skipped.

## 3. Tickers
- Symbol and unsupported-coin regexes accept an optional quote suffix: `(?:[-/]?usdt?|[-/]?usd)?` before the closing
  `\b`. So BTCUSDT, BTC/USDT, ETH-USD and SOLUSDT are recognised.

## 4. Robustness
- `make_tool`:
  - return None (and log with `ask.log_exception`) when loading the bars or the selection fails;
  - inside `run_tool`, an exception in `parse_request` → None (the normal path);
  - an exception in `run` → the `unavailable` refusal, as now.
- `ask.Pipeline.stage`: wrap `self.tool(question)` in try/except. On error, log it and continue as if the tool
  returned None.

## 5. Sealed history and coverage (`tool.run`)
- After selecting `bars` (symbol rows with `open_time <= end`), if any of those bars has `split == "test"` or
  `open_time >=` the test start (ms), call `guard.require_frozen("Split 'test'")`. This covers bars before the
  window too.
- Require full coverage. The first period bar's `open_time` must equal the start ms and the last must equal the end
  ms; otherwise `ValueError`.

## 6. Answer checks (`ask.py`)
- Extend `_ADVICE` (case-insensitive) with these alternatives:
  - `(?:you|we|I|one)\s+(?:could|should|can|might|may)\s+(?:go|be)\s+(?:long|short)`
  - `(?:open|enter|take)\s+(?:a\s+)?(?:long|short)(?:\s+\w+){0,2}\s+position\s+(?:now|today|tomorrow|this\s+week)`
  - `(?:is|are)\s+(?:set|likely|expected|poised)\s+to\s+(?:rise|fall|climb|drop|rally|crash|go\s+up|go\s+down)`
  - `will\s+(?:rise|fall|climb|drop|rally|crash|go\s+up|go\s+down|outperform|underperform)`
- `_check_answer`: when a `TL-TOOL-` card is attached and the answer (citations removed) matches the tool's
  unsupported-coin regex → reason `"unsupported_asset"`. Check it after the number check and before the forbidden
  wording check.

## 7. Space guard (`scripts/build_space.py`)
- `check_no_sealed_rows`: an `open_time` column of any numeric dtype (int or float) with a value ≥ the test start ms
  is sealed.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean.
