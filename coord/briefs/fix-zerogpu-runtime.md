# Codex brief — ZeroGPU worker_init "No CUDA GPUs are available" (space_smoke) — Tier: routine (smoke app), full strength

Work ONLY in this git worktree (branch `fix/zerogpu-runtime`). Python: `/home/neelsabharwal/projects/tradelens-ai/.venv/bin/python`.
Read: `space_smoke/app.py`, `tests/test_space_smoke.py` (the new tests at the end describe the fix), `coord/SPEC.md` §5.

## Evidence (Space logs, 4 Dec 2026)
Model loaded fine at startup; on the first question, `spaces/zero/wrappers.py worker_init -> torch.init -> torch.Tensor([0]).cuda() -> RuntimeError: No CUDA GPUs are available`, surfaced as `ZeroGPUTaskException: RuntimeError`. Before calling `generate`, `answer()` ran MiniLM encoding (torch compute) in the main process. A documented case (github.com/iamcroody/…/pull/8, commit eb065cf: "Encoding … with torch in the main process is what breaks the workers"; also CPU backward() in the parent reproduces it, discuss.huggingface.co/t/180008) matches. Also `torch.cuda.is_available()` is called at import even on ZeroGPU.

## Change (space_smoke/app.py only)
1. `cuda_available(env) -> bool`: returns False WITHOUT touching `torch.cuda` when `_zero_gpu_enabled(env)` (ZeroGPU is decided by the env var); otherwise `torch is not None and torch.cuda.is_available()`. Use it for `BACKEND`.
2. On the `gpu` backend, at module level: `os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")` before any tokenizer use; load the MiniLM embedder at module level on `device="cuda"` (ZeroGPU docs: models placed on cuda at module level) next to the LLM, inside the same try/except that sets `LOAD_ERROR`; call `faiss.omp_set_num_threads(1)` before building/searching the index (CPU thread pools do not survive the fork into the GPU worker). Build the FAISS index lazily inside the pipeline (inside the worker), never in the main process on the gpu backend.
3. `build_prompt(passages, question) -> str` (move the existing prompt text there, unchanged).
4. `gpu_pipeline(question) -> str`: `retrieve(question, k=2)` → `build_prompt` → `generate(prompt)` (look `generate` up as a module global at call time). On the gpu backend with `spaces`, decorate THIS function with `spaces.GPU(duration=…)` instead of `generate` (keep the duration env/default).
5. `keyword_retrieve(question, k=2) -> list[tuple[dict, float]]`: pure Python (no numpy/torch/faiss), lowercase word overlap between question and title+text (strip punctuation; ignore a small stop-word set), score = overlap count (or a simple normalised overlap), stable ties by doc order; always returns k passages.
6. `answer()`: for `BACKEND == "gpu"`: try `gpu_pipeline(question)` → `(text, "llm-gpu")`; on exception keep the existing logging + redacted `LLM error:` line, but the extractive fallback passages come from `keyword_retrieve` (never the torch embedder). `cpu` and `extractive` backends keep today's behaviour exactly (embedder retrieval in-process, then `generate` for cpu).
7. Update `space_smoke/README.md` briefly (one paragraph: on ZeroGPU the main process runs no torch; retrieval+generation run inside the GPU call; fallback is keyword retrieval).

## Done
`… -m pytest -q tests/test_space_smoke.py` all pass (do not edit tests), `… -m ruff check space_smoke tests/test_space_smoke.py` clean (ruff at `/home/neelsabharwal/projects/tradelens-ai/.venv/bin/ruff`). Do not commit. Out of scope: everything outside `space_smoke/`.
