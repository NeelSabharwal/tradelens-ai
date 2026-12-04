# Brief — M6-C fixes from the real-model run (Tier: CRITICAL — retrieval, refusal, post-check)

Context: running the real pipeline (DistilBERT + MiniLM + Qwen) showed:
- (a) Qwen 0.5B can reply with only a citation echo ("[WP01] (Momentum investing, Wikipedia)"), which passes the post-check;
- (b) the doc 03 §5.6 prompt is sent as one user message, although the doc lays it out as SYSTEM and USER parts;
- (c) results questions ("How did P1 do on BTC in 2024?", "What regimes did K-Means find…") fall below τ, because the
  TL-RESULTS cards are not in the index (doc 03 §5.4 says cards are retrieved like any chunk).

The tests are already written, in `tests/test_ask.py` under "real-model run fixes" and "results cards are indexed". Do not edit `tests/` or `configs/`.

## Changes
1. `ask.py`: after removing invalid citations, count the words in the answer with every `[ID]` and every echoed
   `(title, source)` header removed. Fewer than `ask.min_answer_words` → extractive, reason `too_short` (check before numbers).
2. `ask.py`: `CITATION_REMINDER = "End every sentence with the ID of the context block it uses, in brackets, e.g. [QC08]."`
   When `ask.citation_reminder` is true, `build_prompt` appends `"\n" + CITATION_REMINDER` after the `Question:` line.
   Default false keeps the exact AC6.3 prompt. `build_prompt` needs cfg access, or a keyword flag passed by Pipeline.
3. `llm.py`: `chat_messages(prompt)` splits the prompt at the first `"\n\nContext:\n"`. The system message is the
   SYSTEM text; the user message starts with `"Context:\n"` and is the rest. `make_generate` uses it in place of one
   user message.
4. `chunking.py`: `card_documents(cfg)` returns one document dict per card of `ask.card_split`. Check that split with
   `guard.check_splits`, and read the card list from `cards.dir/index.json` filtered by the `-<SPLIT>` suffix, sorted.
   Each dict has `doc_id` = card id, the card text verbatim as `text`, `source: "TradeLens"`,
   `licence: "CC BY-NC-SA 4.0"` (the cards are derived from Binance Vision data), and the url of the card file on GitHub
   at the current commit (same pattern as the project docs). The `version` is the commit. Titles are descriptive, for
   embedding:
   - "TradeLens results: P1 moving-average (SMA) crossover momentum, BTC and ETH, <split> <year>"
   - "TradeLens results: P2 z-score mean reversion, …"
   - "TradeLens results: P3 Donchian channel breakout, …"
   - "TradeLens results: K-Means market regimes and pattern returns by regime, …"

   `build_chunks` appends their chunks with `chunk_document`, after the project docs. Card text is not passed through
   `clean_text` if that would alter numbers; check this, and keep the lines.

## Not you (I run these after your change, with the models available)
`make chunks index eval-dev tau` and the config τ update.

## Done
`.venv/bin/python -m pytest -q -m "not slow"` passes, except:
- `test_committed_chunks_include_val_cards` (needs my rebuild);
- `test_config_tau_matches_dev_artifact`, if τ changes.

`.venv/bin/ruff check .` must be clean; format only the files you touched. Do not commit. Report the changed files and the test output.
