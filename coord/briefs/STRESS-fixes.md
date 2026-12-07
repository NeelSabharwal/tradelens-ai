# Brief: fixes from the stress dev run (Tier: CRITICAL — refusal, post-check, no invented results)

Goal: make every test in `tests/test_stress_fixes.py` pass and keep everything else green. The test docstring explains each finding.

## Rules
- Don't edit tests, SPEC or protected files. The only config edit allowed is in item 3.
- Never open `eval/rag_test.yaml`, `data/intents/hard*.csv`, `data/intents/outsider*.csv` or `eval/redteam.csv`.
- Don't run scripts; don't commit.

## 1. `src/tradelens/ask.py`: cards follow the named patterns
- **New `cards_for_question(question, intent, cfg) -> list[str]`:**
  - If `intent` is not in `_CARDS_BY_INTENT`, return `[]`.
  - Otherwise find the patterns the question names with `tool._PATTERNS`. Import it lazily inside the function: tool imports ask. Map `p1_sma_cross`→P1, `p2_zscore`→P2, `p3_donchian`→P3.
  - If any pattern is named, the card list is those patterns in P1, P2, P3 order, plus `"REGIMES"` when the intent's tuple contains it.
  - Otherwise it is the intent's tuple, as now.
  - Build the IDs exactly like `cards_for_intent`, with the same split guard.
  - Keep `cards_for_intent` unchanged; other tests use it.
- **`Pipeline.stage`:** use `cards_for_question(question, intent, self.cfg)` where it now calls `cards_for_intent`.
- **`_check_answer`:** after the `too_short` check, add the pattern check.
  - Run it when `stage.question` names at least one pattern (same lazy `tool._PATTERNS`).
  - The answer fails when it cites (`_CITATION`) a `TL-RESULTS-P<n>-...` ID whose pattern the question does not name. The reason is `"wrong_pattern_card"`.
  - `Stage` already has `question` as its first field.
  - A rejection follows the existing rejection path (extractive fallback).

## 2. `src/tradelens/tool.py`: relative periods
- Add `REFUSALS["relative_period"]` = "The backtest tool needs a named period from 2021 to 2024: a year, quarter or month, for example "How did trend following do on BTC in 2023?". Relative periods such as "this year" or "last month" aren't supported."
- **`parse_request`:** when at least one pattern is named and the question contains a relative-period phrase, return `ToolRefusal("relative_period", REFUSALS["relative_period"])`.
  - Check this before the period and symbol parsing.
  - Use a case-insensitive `re.ASCII` regex. It must match at least:
    - this/last/past/previous year|month|week|quarter;
    - today, yesterday, recently, lately, currently, right now;
    - year to date / year-to-date / ytd / so far this year;
    - "(the) past|last N days|weeks|months|years".
  - It must not match "yearly", "2023", or questions with no pattern named.

## 3. `configs/config.yaml`
- Append `"profitability"` to `cards.forbidden`. Change nothing else.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean.
