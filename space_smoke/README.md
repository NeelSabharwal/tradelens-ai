---
title: TradeLens AI
emoji: 📈
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Retrieval and generation smoke test
---

# TradeLens AI — ZeroGPU smoke test

This Gradio app retrieves passages from ten short documents about historical trading research methods. It uses MiniLM and FAISS on CPU. When generation is enabled, Qwen answers from the retrieved passages. If generation fails, the app quotes the passages with their source IDs.

Historical research only. Not investment advice.

## Backends and environment variables

Set `TRADELENS_LLM_BACKEND` to one of the following values.

- `extractive` quotes the retrieved passages.
- `cpu` is the default and loads `Qwen/Qwen2.5-0.5B-Instruct` on first generation. Override the model with `TRADELENS_CPU_MODEL`.
- `gpu` loads `Qwen/Qwen2.5-1.5B-Instruct` onto CUDA at startup. Override the model with `TRADELENS_GPU_MODEL`.
- `auto` selects `gpu` when CUDA is available or `SPACES_ZERO_GPU` is truthy, and `cpu` otherwise. Use `auto` on the ZeroGPU Space.

When `spaces` is available, `TRADELENS_GPU_DURATION` sets the generation allocation in seconds and defaults to 30. When `SPACE_ID` is set, the app uses Gradio's default host unless `--host` is supplied.

## Run locally

From the smoke app directory, install the requirements and launch on `127.0.0.1`.

```bash
python -m pip install -r requirements.txt
TRADELENS_LLM_BACKEND=extractive python app.py
```

Add `--share` to create a public Gradio link.

```bash
TRADELENS_LLM_BACKEND=extractive python app.py --share
```
