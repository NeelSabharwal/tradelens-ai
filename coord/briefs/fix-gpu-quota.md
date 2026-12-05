# Brief — fix/gpu-quota: a clearer quota fallback and a labelled GPU fallback reason (Tier: CRITICAL — fallback path; owner-approved 5 Dec 2026)

## Context
The live Space logs `spaces.zero.errors.ZeroGPUQuotaExceeded` when ZeroGPU refuses a call because the visitor has no quota left. The owner approved two changes, and I have already applied the config and SPEC parts:
- `llm.gpu_duration_s: 15`;
- a quota-specific header (SPEC AC6.5).

Tests that define done: the "GPU quota fallback" sections at the end of `tests/test_ask.py` and `tests/test_app.py` (read them).

## Changes
1. `src/tradelens/ask.py`:
   - Add `QUOTA_HEADER` with the exact text from the test.
   - `Pipeline.answer(question, *, unavailable: str | None = None)`. When `unavailable` is set and the final mode is `extractive` with no LLM text (`raw_text is None`):
     - the reason becomes `unavailable`;
     - the header is `QUOTA_HEADER` if `unavailable == "gpu_quota"`, else `EXTRACTIVE_HEADER`.

     Refusals and their reasons are unchanged. The existing stderr line `answer mode=extractive reason=<reason>` must show the new reason. Thread it through `finish`/`_finish_text`/`_extractive` with a keyword argument; do not post-process strings.
2. `app/app.py` `_GpuPipeline.answer`:
   - If `gpu_stage` raises an exception whose class name is `ZeroGPUQuotaExceeded`, call `_fallback_pipeline().answer(question, unavailable="gpu_quota")`. Match on `type(exc).__name__`, so nothing imports `spaces`.
   - For any other exception, use `unavailable="gpu_unavailable"`.
   - For the `retrieval_unavailable` stage, also use `gpu_unavailable`.
   - Keep the existing `log_exception` call.

## Out of scope
- `tests/`, `configs/` and `coord/SPEC.md` (already done).
- Prompt, model and thresholds.
- `space_smoke/`.

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes.
- `.venv/bin/ruff check .` is clean; format only the files you touch.

Do not commit. Report the changed files and the test output.
