# Brief — M6 adversarial review, round 1 (Tier: CRITICAL)

The tests are in `tests/test_ask.py` and `tests/test_app.py`, sections "adversarial review round 1". Do not edit `tests/` or `configs/`.
Files in scope: `src/tradelens/ask.py`, `llm.py`, `app_ui.py`, `app/app.py`, `scripts/build_app_data.py`, `src/tradelens/cards.py` (only if needed for the wording helper).

## Fixes
1. **Sealed card chunks.** `Pipeline.stage` drops every retrieved hit whose `doc_id` is a TL-RESULTS card of a split that `guard` does not authorise. Today that means any `TL-RESULTS-*-TEST` chunk unless FREEZE=1; derive this from the card id suffix and `guard` and don't hard-code it. Drop them before layer 2, the prompt, sources and the extractive text. `make_retriever` searches `k + n_sealed_rows` and filters too, so k hits remain where possible. `keyword_retrieve` filters the same way.
2. **Number check.** Treat as a number token every maximal run matching `[A-Za-z0-9_.,%/=+\-−]*\d[A-Za-z0-9_.,%/=+\-−]*`, after stripping trailing sentence punctuation. Normalise `−`→`-`, `" %"`→`"%"` (the space before `%`) and thousands commas. Each answer token must equal a token of the evidence (attached cards plus retrieved chunk texts) normalised the same way. So:
   - `12%` ≠ `12 bps`;
   - `−1.25` ≠ `1.25`;
   - `USD999` needs `USD999`;
   - `22.8%` = `22.8 %`.

   Citation brackets are removed before this check, as today.
3. **Advice wording.** Besides `cfg cards.forbidden`, reject answers matching advice patterns: "you/traders/investors should (buy|sell|purchase|short|go long|go short|enter|exit)", "(I|we) recommend (buying|selling|purchasing|shorting)", and "(buy|sell|purchase) (bitcoin|btc|eth|ether|ethereum) (now|today|tomorrow)". Reason `forbidden_wording`. Put the patterns in one helper; a regex constant in `ask.py` is fine.
4. **Extractive wording.** In the extractive passages, skip any sentence that hits the forbidden/advice check and take the next sentence instead, still up to N sentences.
5. **Citations.** Repeatedly remove the innermost bracket groups that are not exactly one valid id until the text is stable. Then remove stray `[`/`]`. A grouped `[QC08, ZZ99]` is removed whole. Only `[<valid id>]` survives.
6. **Markdown and HTML.** Before the checks:
   - drop Markdown images `![...](...)` completely;
   - turn links `[text](url)` into `text`;
   - remove HTML tags and bare `http(s)://` URLs from the LLM answer.

   Then run the citation check.
7. **GPU init.** In `app/app.py`, wrap the whole gpu-branch initialisation in `try/except Exception`. On failure, log the traceback to stderr and set `PIPELINE` to the keyword fallback pipeline (no generator), so the app always starts.
8. **Layer 1 first in the app.** Add `app_ui.make_app_pipeline(cfg, backend)`: it loads the classifier on the first question, and the retriever and generator only after layer 1 has passed. Use a lazy `retrieve` callable and a lazy `generate`. `build_demo` uses it when no pipeline is injected.

   In `ask.Pipeline.stage`, a `retrieve` exception becomes a refusal with reason `retrieval_unavailable` and the answer "Source retrieval is unavailable right now. Please try again." Never include the exception text.
9. **Keyword fallback.** `keyword_retrieve` scores each chunk as matched-content-words / content-words of the query, a value from 0 to 1. Layer 2 with `tau=None` refuses below `ask.keyword_min_fraction`; I'm adding that key to the config as 0.6.
10. **Equity.**
    - `build_app_data.py` also writes test curves when FREEZE=1 (it uses `guard`).
    - It stores provenance in the parquet schema metadata under key `tradelens`: JSON with `config_hash`, `git_commit` and `base_cost_bps`.
    - `patterns_view` reads `cfg.get("app", {}).get("equity_path", "artifacts/app/equity.parquet")`. If the last strategy value differs from `1 + cum_return` of the metrics row (rel 1e-9), or the provenance base cost differs, it returns an empty equity frame and adds "Equity curve is out of date; run `make app-data`." to the note.

    Re-run `make app-data` afterwards.

## Done
`.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean (format only the files you touched). Do not commit. Report the changed files and the test output.
