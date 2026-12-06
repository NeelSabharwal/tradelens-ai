# Brief: engine-written comparison for tool answers (Tier: CRITICAL — no LLM arithmetic, refusal path)

## Why
In a live check, the 3B model answered "How did the breakout pattern do on BTC in 2024?" with only card numbers, but
attributed them to the wrong side: it gave buy-and-hold's 121.0 % to the pattern and reversed the drawdowns. The
number post-check cannot catch mis-attribution. So the engine writes the comparison from a template, and the LLM adds
only a short method explanation with citations and no numbers.

Goal: make every test in `tests/test_backtest_tool.py` pass (the new section "deterministic comparison for tool
answers" plus three updated tests) and keep everything else green.

## Rules
- Don't edit tests, SPEC, configs or protected files.
- Never open `eval/rag_test.yaml`, `data/intents/hard*.csv`, `data/intents/outsider*.csv` or `eval/redteam.csv`.
- Don't run scripts; don't commit.

## 1. `src/tradelens/tool.py`
- **`class ToolCard(NamedTuple)`** with fields `card_id: str`, `text: str`, `summary: str`.
  - `make_tool`'s `run_tool` returns `ToolCard(*card(...), summary(...))` on success.
  - `card()` keeps returning a 2-tuple.
- **`summary(request, results, cfg) -> str`**: one line per symbol in request order, then a final line, joined with `\n`.
  - Per symbol (exactly):
    `{symbol}, {start} to {end}, costs {cost} bps per side: the {pattern label} pattern had a cumulative return of {pct}, Sharpe {ratio}, max drawdown {pct} and {n} trade(s) [{card_id}]. Buy-and-hold over the same hours had a cumulative return of {pct}, Sharpe {ratio} and max drawdown {pct} [{card_id}].`
    - Use "trade" when n == 1, otherwise "trades".
    - Use the same `_percent` and `_ratio` formatters as the card, so every figure appears on the card.
  - Final line: `These are historical results, not a forecast [{card_id}].`
  - The expected string is `_P3_SUMMARY` in the tests.
  - No comparative or judgement words.
- Update the module docstring: the engine writes the figures; the LLM only explains the method.

## 2. `src/tradelens/ask.py`
- **Tool result handling in `Pipeline.stage`:**
  - Accept a 2-tuple `(card_id, text)` or a `ToolCard`.
  - Store the engine text on `Stage` as a new field `tool_summary: str | None`:
    - the `ToolCard.summary`;
    - for a 2-tuple, the card text itself.
- **Prompt for the tool route** (a TL-TOOL card attached), in `build_prompt` or a sibling:
  - The context includes only the tool card's **header lines** (everything before its first blank line), not the
    per-symbol figures, plus the retrieved hits as now.
  - Replace the numbers rule with the new constant `TOOL_RULES` = "The figures are computed by the backtest engine
    and shown to the reader separately. Explain in at most 3 sentences how the pattern and the backtest method work.
    Write no numbers, digits or percentages, and do not compare the pattern with buy-and-hold."
  - The test asserts `TOOL_RULES` is in the prompt and no figure is.
- **`_check_answer`, when a TL-TOOL card is attached:**
  - After the citation and `too_short` checks, strip citations (`_CITATION`) and check:
    - any digit, `%` or the word "percent"/"per cent" → `"tool_numbers"`;
    - else `\b(better|worse|outperform\w*|underperform\w*|beat|beats|beating)\b` (case-insensitive) →
      `"tool_comparison"`;
    - then `unsupported_asset`, then forbidden wording, as now.
  - The old evidence-based number check stays for non-tool answers only.
- **`_finish_text` with a tool card:**
  - An accepted LLM answer is `f"{stage.tool_summary}\n\n{llm_answer}"`, mode `llm`.
  - `DONT_KNOW` → `"extractive"`, reason `"dont_know"`, with the extractive tool text.
  - Any rejection → extractive, as now.
  - Non-tool behaviour is unchanged (a DONT_KNOW without a card stays a refusal).
- **`_extractive` with a tool card:**
  - `header + "\n\n" + tool_summary + "\n\n" + card text`.
  - When `tool_summary` is the card text itself (a 2-tuple tool), don't repeat it: `header + "\n\n" + card text`.
  - The headers stay `EXTRACTIVE_TOOL_HEADER` / `QUOTA_TOOL_HEADER`.

## 3. `scripts/eval_tool_llm_dev.py` (new)
- Usage: `python scripts/eval_tool_llm_dev.py <label> ollama:<tag>`.
- Runs the `expected: run` questions of `eval/tool_dev.yaml` through `ask.Pipeline(cfg, classifier,
  llm.make_retriever(cfg), generate, tool=tool.make_tool(cfg))`.
  - `generate` posts to a local `ollama serve` exactly as in the docstring example below.
- Records per question: id, mode, reason, seconds, raw LLM text, final answer.
- Summary: n, `n_llm_accepted`, rejections by reason, median seconds.
- Writes `eval/results/tool_llm_dev/<label>.json` with provenance (`config_hash`, `git_commit`, questions path).
- It must not name any sealed file (the test checks the strings `rag_test`, `hard`, `outsider`, `redteam`).

Ollama call to mirror (no new dependency; `requests` is installed):
```python
requests.post("http://127.0.0.1:11434/api/chat", json={"model": tag, "messages": llm.chat_messages(prompt),
    "stream": False, "options": {"temperature": 0, "top_k": 1, "num_predict": cfg["llm"]["max_new_tokens"],
    "num_ctx": 4096, "seed": 42}}, timeout=900)
```

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean.
