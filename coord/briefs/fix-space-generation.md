# Brief — fix/space-generation: privacy-safe diagnostics for the extractive fallback (Tier: CRITICAL — refusal/fallback path)

## Context
On the live ZeroGPU Space every in-scope question answers "Extractive". The Space logs show no error, because every failure is swallowed silently:
- `ask.Pipeline.stage` catches retrieval and generation exceptions;
- `app/app.py` `_GpuPipeline.answer` catches `gpu_stage` exceptions and re-runs the question on the keyword fallback (the live answers show confidence 1.00, which is the keyword classifier);
- post-check failures are never logged.

We need log lines that name the cause. They must never include visitor text or exception messages.

Tests that define done: the "live Space diagnostics (fix/space-generation)" sections at the end of `tests/test_ask.py` and `tests/test_app.py` (read them).

## Changes
1. Add a small helper in `src/tradelens/ask.py`, e.g. `log_exception(where: str, exc: BaseException)`. Model it on `app_ui.ask_handler`. It prints to stderr:
   - a header line `tradelens: <where> failed: <ExceptionType>`;
   - `traceback.print_tb(exc.__traceback__)`.

   Never print `str(exc)` or the question. Flush stderr.
2. Call the helper in `Pipeline.stage`:
   - where retrieval fails, with `where="retrieval"`, plus the refusal reason `retrieval_unavailable` on the header line;
   - where generation fails, with `where="generation"`.
3. In `Pipeline.finish`, when the final mode is `extractive`, print one line to stderr: `tradelens: answer mode=extractive reason=<reason> intent=<intent>`. Print nothing for `llm` answers. Refusals: print `mode=refused reason=<reason>` as well. Never print the question.
4. In `app/app.py` `_GpuPipeline.answer`:
   - When `gpu_stage` raises, call the helper with `where="gpu_stage"` before falling back.
   - When the stage returns `retrieval_unavailable`, print `tradelens: gpu_stage reason=retrieval_unavailable; using keyword fallback`.

   (The retrieval traceback itself is printed inside the stage.)

## Out of scope
- `tests/` and `configs/`.
- Prompt text, model choice, thresholds and post-check rules. These are SPEC-fixed (AC6.3–AC6.5).
- The UI.

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes.
- `.venv/bin/ruff check .` is clean; format only the files you touch.

Do not commit. Report the changed files and the test output.
