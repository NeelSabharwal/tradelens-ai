# Brief: tool answers written entirely by the engine (Tier: CRITICAL — no LLM arithmetic, refusal path)

## Why
On the tool route the LLM's method paragraph kept failing:
- on the 8 tool dev questions, the 7B had 6 of 8 rejected for digits (`eval/results/tool_llm_dev/ol7b.json`);
- the accepted ones added unsupported claims;
- live, it said trades are "held until the close of the next hour", which is wrong.

So a tool answer is the templated engine summary plus fixed method sentences quoted verbatim from
`docs/project/TL-METHOD.md`. There is no LLM call and no retrieval.

Goal: every test in `tests/test_backtest_tool.py` passes (new section "engine-only tool answers"), and everything
else stays green.

## Rules
- Don't edit tests, SPEC, configs or protected files.
- Never open `eval/rag_test.yaml`, `data/intents/hard*.csv`, `data/intents/outsider*.csv` or `eval/redteam.csv`.
- Don't run scripts other than tests; don't commit.

## `src/tradelens/tool.py`
- `ToolCard(NamedTuple)`: `card_id`, `text`, `summary`, plus `method: str = ""`.
- `method_text(request) -> str`: `f"{pattern sentences} {timing sentences} [TL-METHOD]"`. Every sentence is copied
  verbatim from TL-METHOD:
  - **P1:** "P1 compares a fast and a slow simple moving average of hourly closes. The position is long when the fast
    average is above the slow average and flat otherwise."
  - **P2:** "P2 measures how far the close is from its n-hour average, in units of the n-hour standard deviation (a
    z-score). It enters long when the z-score falls below minus k, and exits when the z-score returns to zero or
    above, or after 48 hours (a time stop)."
  - **P3:** "P3 enters long when the close rises above the highest high of the previous n hours. The current bar is
    excluded from the channel. It exits when the close falls below the lowest low of the previous n/2 hours."
  - **Timing, always:** "A signal at hour t uses only bars that closed at or before t. The position decided at the
    close of hour t is held during the next hour, t+1. The strategy return in hour t+1 is the position times the
    simple price return of that hour, minus the cost per side times the change in position."
  - If any sentence differs from TL-METHOD in whitespace-normalised form, the test says which one.
- `make_tool`'s `run_tool` returns `ToolCard(*card(...), summary(...), method_text(request))`.

## `src/tradelens/ask.py`
- **`Stage`:** add `tool_method: str | None = None`.
- **`Pipeline.stage`:** when the tool returns a card (`ToolCard`, or a 2-tuple `(card_id, text)`), return straight
  away with `Stage(question, intent, confidence, hits=[], cards={card_id: text}, tool_summary=…, tool_method=…)`.
  - `tool_summary` is the `ToolCard.summary`, or the card text for a 2-tuple.
  - There is no retrieval and no generation on this route.
  - The layer-1 refusal and tool refusals stay as they are, and the tool still runs after layer 1.
- **`finish` / `_finish_text`:** when a `TL-TOOL-` card is attached:
  - mode `"engine"`, reason None;
  - answer `summary + "\n\n" + method` (just `summary` when the method is empty);
  - whatever `unavailable` is.
  - Print `tradelens: answer mode=engine intent=<intent>` to stderr, as for the other modes (no question text).
- **`AskResult.sources`** for an engine answer is two rows built in `ask`, not from hits:
  - the card: `{"id": card_id, "title": "TradeLens backtest computed for this question", "source": "TradeLens
    backtest engine", "licence": "MIT", "url": "", "score": None}`;
  - TL-METHOD, only when the method text is non-empty: `{"id": "TL-METHOD", "title": "TradeLens method notes
    (TL-METHOD)", "source": "TradeLens", "licence": "MIT", "url":
    "https://github.com/NeelSabharwal/tradelens-ai/blob/main/docs/project/TL-METHOD.md", "score": None}`.
  - With `include_source_text`, add `"text"` (the card text or the method text).
- **Remove the tool-route LLM code that is now dead:** `_TOOL_SYSTEM`, `TOOL_RULES`, `ENGINE_TOOL_HEADER`,
  `EXTRACTIVE_TOOL_HEADER`, `QUOTA_TOOL_HEADER`, the TL-TOOL branch in `build_prompt`, the tool branch in
  `_extractive`, and the `tool_text` / `rejected` handling in `_finish_text`.
  - **Keep** the TL-TOOL branch in `_check_answer` (`tool_numbers`, `tool_comparison`, `unsupported_asset`). It is
    defensive and is still tested directly.

## `src/tradelens/app_ui.py`
- `mode_badge`: add `"engine": "Backtest engine"`.
- `sources_table` must handle `score` None (shown blank).
- The About text says the backtest answer is written by the engine with method notes from TL-METHOD, and no
  language model is involved.

Done = `HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/src /home/neelsabharwal/projects/tradelens-ai/.venv/bin/python -m pytest -q -m "not slow" -p no:cacheprovider` passes and `ruff check .` is clean.
