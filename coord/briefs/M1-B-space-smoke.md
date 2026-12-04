# Codex brief M1-B — ZeroGPU smoke app `space_smoke/` (T1.7) — Tier: routine

Read first: `coord/SPEC.md` §5 (LLM backend bullet, launch modes, hosting) and AC1.10; `coord/DECISIONS.md` entries "Smoke app uses the SPEC §5 backend mapping" and "ZeroGPU detection"; `docs/research/03_architecture_methods_deployment.md` §8.3 (structure sketch).

## Goal
A minimal, self-contained Gradio app that will be uploaded as the Space root of the ZeroGPU Space `NeelSabharwal/tradelens-ai` (Gradio 6.33.0, Python 3.12), and that also runs locally on CPU and with `--share`.

## Done = these pass, lint clean
`.venv/bin/python -m pytest -q tests/test_space_smoke.py -k "not deploy_workflow"` and `.venv/bin/ruff check space_smoke`. Do not edit `tests/`. If a test looks wrong, stop and say why.

## Files in scope (create)
- `space_smoke/app.py` — single file, imports nothing from `tradelens` (must be self-contained on the Space). Module-level API the tests use:
  - `DOCS`: exactly 10 dicts `{id, title, text}` with short original texts (2–3 sentences each, written by you; topics: look-ahead bias, next-bar execution, transaction costs, SMA crossover, z-score mean reversion, Donchian breakout, volatility regimes, train/val/test splits, Sharpe ratio annualisation with 8,760 h, survivorship / data-snooping). IDs `S01`…`S10`. Neutral, educational, no profitability or advice wording, no numbers presented as results.
  - `resolve_backend(setting, cuda_available, zero_gpu) -> str` in {extractive, cpu, gpu}; `auto` → `gpu` if cuda_available or zero_gpu else `cpu`; unknown → `ValueError`.
  - `BACKEND`: resolved at import from env `TRADELENS_LLM_BACKEND` (default `cpu`), with `zero_gpu` = env `SPACES_ZERO_GPU` truthy, and `cuda_available` = `torch.cuda.is_available()` only when torch is importable.
  - `HAS_SPACES`: `True` only if `import spaces` succeeds (treat `ImportError` and a `None` entry in `sys.modules` as absent). If present, `generate` is wrapped with `spaces.GPU(duration=int(env TRADELENS_GPU_DURATION or 30))`; otherwise a plain function.
  - Model ids: `cpu` → env `TRADELENS_CPU_MODEL` or `Qwen/Qwen2.5-0.5B-Instruct`; `gpu` → env `TRADELENS_GPU_MODEL` or `Qwen/Qwen2.5-1.5B-Instruct`; embeddings `sentence-transformers/all-MiniLM-L6-v2`.
  - **`gpu` branch only:** load tokenizer + model at module level in bfloat16 and call `.to("cuda")` at module level (ZeroGPU requirement). `cpu` branch: lazy-load on first `generate` call. `extractive`: never import transformers or load an LLM.
  - Embedder + FAISS `IndexFlatIP` on normalised vectors: built lazily on first retrieval (never at import), always on CPU. `set_embedder(obj)` replaces the embedder (anything with `.encode(texts, normalize_embeddings=True)` returning a float32 array) and resets the index.
  - `retrieve(question, k=2) -> list[(doc, score)]`.
  - `generate(prompt) -> str`: chat template, greedy (`do_sample=False`), `max_new_tokens=220`, returns only the new text.
  - `answer(question) -> (text, mode)`: retrieve top 2; if `BACKEND == "extractive"` → extractive answer: the top passages quoted with `[S0x]` citations and the line "(extractive mode: no LLM used)"; otherwise build a short prompt ("answer only from the sources, cite [S0x], no forecasts or advice") and call `generate`; on **any** exception (quota, GPU, timeout, load failure) return the extractive answer with mode `extractive` (never a traceback). LLM mode returns mode `llm-cpu` or `llm-gpu`. Empty question → short prompt to type one, mode `extractive`.
  - `build_demo() -> gr.Blocks`: title "TradeLens AI — ZeroGPU smoke test", a textbox, button, answer Markdown, a mode label, a status line showing backend + model + `HAS_SPACES`, 3 example questions, footer "Historical research only. Not investment advice." Must not load any model.
  - `if __name__ == "__main__":` argparse `--share` (bool) and `--host` (default `127.0.0.1` locally; when env `SPACE_ID` is set use Gradio defaults) → `build_demo().launch(...)`. On the Space, `python app.py` is run with no args.
- `space_smoke/requirements.txt` (what the Space installs; ZeroGPU): `torch>=2.8`, `transformers>=4.45`, `sentence-transformers>=3`, `faiss-cpu>=1.8`, `numpy`, and `gradio>=4` (the Space SDK provides gradio 6.33.0, which satisfies it). Add `accelerate` only if the code actually needs it. Do not list `spaces` (preinstalled on ZeroGPU; optional locally).
- `space_smoke/README.md`: Space front-matter: `title: TradeLens AI`, `emoji: 📈`, `colorFrom: blue`, `colorTo: gray`, `sdk: gradio`, `sdk_version: 6.33.0`, `python_version: "3.12"`, `app_file: app.py`, `pinned: false`, `license: mit`, `short_description` ≤ 60 chars. Body: what this smoke test is, backends and env vars, "Historical research only. Not investment advice.", local run commands (`TRADELENS_LLM_BACKEND=extractive python app.py`, `--share`).

## Out of scope
Everything outside `space_smoke/`. No new dependencies in the venv. Do not download models in tests; do not run the app against the network.

## Constraints
Simple readable code; no stack traces in the UI; no visitor logging; no profitability/forecast/advice wording.
