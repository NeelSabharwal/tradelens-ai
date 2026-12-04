# Research log — TradeLens AI

The pre-build research package lives in `docs/research/` (start with `docs/research/README.md`). Cite it as "doc 0N §x".

New research done during the build (library versions, API behaviour, licence checks, Hugging Face rules) goes below, newest first, one entry per topic: date, question, finding, sources with URLs and access date, and whether it contradicts `coord/SPEC.md` (if it does, add a `coord/QUESTIONS.md` entry and keep the spec's default until the owner answers).

---

<!-- entries go here -->

## 2026-12-04 · ZeroGPU detection, Space state, local Python
- **Question:** how can the app tell it runs on ZeroGPU without `spaces` being required, and what does the owner's Space look like?
- **Findings:**
  - The `spaces` package (v0.53.0 wheel from PyPI, `spaces/config.py`) identifies ZeroGPU Spaces by the env var `SPACES_ZERO_GPU=true`; `spaces.GPU(duration=…)` is the decorator signature (`spaces/zero/decorator.py`). Source: https://pypi.org/project/spaces/ (wheel inspected 4 Dec 2026).
  - `hf spaces info NeelSabharwal/tradelens-ai` (read-only, 4 Dec 2026): SDK gradio, `sdk_version` 6.33.0, `python_version` 3.12, requested hardware `zero-a10g`, public, stage `NO_APP_FILE` (only README + .gitattributes). Local pins use gradio 6.33.0 to match.
  - `hf upload … --delete <glob>` removes stale remote files in the same commit (`hf upload --help`, huggingface_hub 2.5.0); `.gitattributes` is never deleted.
  - Installed CPU wheels on 4 Dec: torch 2.15.0+cpu (≥ 2.8 required by ZeroGPU), transformers 5.26.0, sentence-transformers 6.3.0, faiss-cpu 1.16.0.
- **Contradicts SPEC?** No.

## 2026-12-04 · Local CPU timing of the smoke app (input for AC7.1b)
- **Question:** how fast is the `cpu` backend (Qwen2.5-0.5B-Instruct, greedy, max_new_tokens 220)?
- **Finding (measured locally, WSL, 16 logical CPUs, torch 2.15.0+cpu):** cold first answer 787 s including the ~1 GB model download; model load + short answer 15.5 s; a warm full-length answer 107 s. The 0.5B answers ignored the sources in both tries (one inverted the meaning of look-ahead bias, one talked about "stocks"), so the extractive fallback and the post-check matter.
- **Implication:** on CPU Basic (2 vCPU) the `cpu` backend will very likely exceed AC7.1b's 60 s → plan the extractive default + "Generate with LLM (slow)" button for the CPU fallback in M7. ZeroGPU timing still to be measured by the owner's smoke deploy.
- **Contradicts SPEC?** No (AC7.1b anticipates it).
