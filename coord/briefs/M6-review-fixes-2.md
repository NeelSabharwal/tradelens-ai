# Brief — M6 adversarial review, round 2 (final round; Tier: CRITICAL)

The tests are in the "adversarial review round 2" sections of `tests/test_ask.py` and `tests/test_app.py`. Do not edit `tests/` or `configs/` (I set `ask.keyword_min_fraction: 0.7`).
Files in scope: `src/tradelens/ask.py`, `llm.py`, `app_ui.py`, `app/app.py`, `scripts/build_app_data.py`.

## Root cause of 1–3: the checks see raw Markdown/HTML, not the text the visitor sees
Make one `_normalise_llm_text(raw)` step that runs before every check, in this order:
1. `html.unescape`, repeated until the text is stable.
2. Remove HTML tags.
3. Delete the characters `* ~ \` # < > | \\`.
4. Strip Markdown images and links, repeated until stable. An image is removed entirely; a link keeps its label.
5. Remove URLs, including protocol-relative `//host/...` and bare `www.` forms.
6. Collapse the whitespace.

The answer returned to the UI is exactly this normalised text, after citation cleanup.

Wording and advice checks run on a copy that also has `_` removed, so `_sell_` reads as `sell`. The displayed text keeps `_` so params like `n_fast=24` survive. Number checks run on the normalised text and the normalised evidence. Extractive passages use the same wording check.

## Other fixes
4. `app/app.py` GPU path: if the GPU stage returns `refusal == "retrieval_unavailable"`, answer with the keyword fallback pipeline, the same as when an exception escapes.
5. `llm.resolve_backend`: on ZeroGPU (`zero_gpu=True`) a `cpu` setting resolves to `gpu`, because the main process must not run torch. `extractive` stays `extractive`.
6. `scripts/build_app_data.py`: add `keep_existing_test(new, old) -> DataFrame`. If the existing artifact has test rows, keep them unchanged and do not recompute them, because a test re-run needs owner approval. Only train/val rows are rebuilt. Use it in `main`.
7. `llm.keyword_retrieve`: extend the stop-word list with common function words (can, i, you, we, it, do, did, be, for, from, by, at, as, or, this, that, which, why, when, where, who, should, would, could, will, my, me, your, with). Score = matched content words / content words.

   `test_keyword_fallback_on_real_chunks` must pass on the committed chunks: the mean-reversion example must score ≥ 0.7 and the funding-rate question < 0.7. If you can't meet both with a principled stop list, stop and report the two scores. Do not tune to the test.

## Done
`.venv/bin/python -m pytest -q -m "not slow"` passes, `.venv/bin/ruff check .` is clean (format only touched files), and `make app-data` has been re-run. Do not commit. Report the changed files and the test output.
