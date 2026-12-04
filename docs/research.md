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
