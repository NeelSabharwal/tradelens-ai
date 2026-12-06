# Brief: the CPU fallback runs in a spawned worker process (Tier: CRITICAL — refusal path, live Space)

## Why
On the live ZeroGPU Space (6 Dec), after one quota fallback had run the CPU classifier and retrieval (Q9 A) in the
main process, every later `@spaces.GPU` call failed in ZeroGPU's `worker_init` with "No CUDA GPUs are available". This
is the same failure as the 4 Dec smoke app (DECISIONS: the main process must never run torch on the gpu backend).

Goal: make `tests/test_app_cpu_fallback.py` pass (the non-slow tests; it uses `tests/fake_cpu_fallback.py`) and keep
everything else green.

## Rules
- Don't edit tests, SPEC, configs or protected files.
- Never open `eval/rag_test.yaml`, `data/intents/hard*.csv`, `data/intents/outsider*.csv` or `eval/redteam.csv`.
- Don't run scripts other than tests; don't commit.

## `src/tradelens/cpu_worker.py` (new)
- `START_METHOD = "spawn"`.
- `build_pipeline() -> ask.Pipeline`: `cfg = load_config()`, then
  `ask.Pipeline(cfg, llm.make_classifier(cfg, device="cpu")[0], llm.make_retriever(cfg, device="cpu"), generate=None,
  tool=tool.make_tool(cfg))`.
- `class CpuFallback(factory: str = "tradelens.cpu_worker:build_pipeline", kwargs: dict | None = None,
  timeout_s: float = 300)`.
  - `.factory` is stored as given.
  - `.started` is True once the worker process exists.
  - `answer(question, unavailable) -> ask.AskResult | None`:
    - On first use, lazily create `concurrent.futures.ProcessPoolExecutor(max_workers=1,
      mp_context=multiprocessing.get_context(START_METHOD))`, under a lock.
    - Submit a module-level function that, inside the worker, imports the factory (`module:attr`), builds the pipeline
      once (cache it in a module global in the worker) and returns `pipeline.answer(question, unavailable=unavailable)`.
    - Wait at most `timeout_s`.
    - Any exception (build failure, broken pool, timeout) → log with `ask.log_exception("cpu_fallback", exc)`, which
      never logs the message, and return None.
    - After a broken pool, the next call may start a new executor.
  - `close()` shuts the executor down.
- The main process must not import torch or any model library for this: import `llm`/`tool` only inside the worker
  function.

## `app/app.py`
- Replace the in-process `_cpu_pipeline()` with a module global `CPU_FALLBACK = cpu_worker.CpuFallback()`. It is
  created at import; no process starts until first use.
- `_fallback_answer(question, unavailable)`:
  - `result = CPU_FALLBACK.answer(question, unavailable)`, read via the module global at call time so tests can swap
    it.
  - If the result is None or its `reason == "retrieval_unavailable"`, use `_fallback_pipeline().answer(...)` (the
    keyword pipeline, unchanged).
- Remove `_cpu_pipeline_lock`/`_cpu_pipeline` if unused.
- Keep everything else (GPU branch, the `retrieval_unavailable` path, logging) as is.

## Space build
- If `scripts/build_space.py` vendors `src/tradelens` by an explicit file list, include `cpu_worker.py`.
  `tests/test_space.py` must stay green.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean.
