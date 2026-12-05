# Brief: Q9 option A, CPU classifier and retrieval in the GPU fallback (Tier: CRITICAL, refusal path AC6.1/6.2/6.5)

Owner decision (5 Dec 2026): when the GPU call fails (ZeroGPU quota or any error), the fallback must use the fine-tuned
classifier and MiniLM dense retrieval **on CPU** with the configured τ, so refusals match the GPU path. Generation stays
off in the fallback (extractive answer with the existing quota/unavailable header). Make the tests in
`tests/test_app_cpu_fallback.py` pass, and keep `tests/test_app.py` green.

## Changes (`app/app.py` only, unless a tiny helper in `src/tradelens/ask.py` is clearly cleaner)
1. Add a lazily built, cached CPU pipeline:
   `ask.Pipeline(CFG, llm.make_classifier(CFG, device="cpu")[0], llm.make_retriever(CFG, device="cpu"), generate=None)`
   with the default config τ. Build it on the **first** fallback answer, never at import, so the ZeroGPU main process
   starts exactly as before. Build it once and reuse it after.
2. Add a fallback function `_fallback_answer(question, unavailable)`:
   - Try the CPU pipeline's `answer(question, unavailable=unavailable)`.
   - Use the existing keyword `_fallback_pipeline().answer(question, unavailable=unavailable)` instead if building the
     CPU pipeline raises (remember the failure so it is not retried every request), if its answer raises, or if its
     result has `reason == "retrieval_unavailable"`.
   - Log failures with `ask.log_exception("cpu_fallback", exc)`: type and location only, never the message or the question.
3. In `_GpuPipeline.answer`, both fallback sites (gpu_stage exception, and `retrieval_unavailable` from the GPU stage)
   call `_fallback_answer`. Update the log line that says "using keyword fallback" to say "using CPU fallback".
4. The GPU-init-failure path (`except Exception:` at startup) keeps the keyword pipeline as now. The models just failed to
   load, so don't retry them there.
5. ZeroGPU: don't import torch or build models at import time beyond what already happens. `spaces` stays imported before
   any model is built. CPU models must be built with `device="cpu"` explicitly.

## Rules
- Pytest only (`-m "not slow"`). Don't download models. Never run anything on the test split or with FREEZE=1.
- Out of scope: `tests/`, `configs/`, everything else.

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes.
- `.venv/bin/ruff check .` is clean, and `ruff format --check` passes on the changed files.
- Do not commit.
