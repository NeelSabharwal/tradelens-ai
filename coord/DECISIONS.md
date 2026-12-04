# DECISIONS log

Newest last. Format: date · decision · reason · alternatives.

## 2026-12-04 · Python 3.12 from a project-local uv bootstrap
- **Decision:** System Python is 3.14 only (WSL Ubuntu). `make setup` uses `python3.12` if on PATH; otherwise it bootstraps `uv` into `.tools/uvenv` (git-ignored) and installs CPython 3.12 into `.tools/python`, then creates `.venv`. Nothing is installed outside the project, no sudo.
- **Reason:** SPEC §5 and ZeroGPU require Python 3.12; CLAUDE.md forbids global installs.
- **Alternatives:** use 3.14 locally (mismatch with the Space, wheel gaps); deadsnakes PPA (needs sudo); global uv install (global).

## 2026-12-04 · Dependencies: `pyproject.toml` ranges + pinned `requirements.txt`
- **Decision:** `pyproject.toml` declares ranges and tool config (ruff, pytest); `requirements.txt` pins exact versions installed on 4 Dec (CPU torch via the PyTorch CPU index). `make setup` installs the pins, then `pip install -e . --no-deps`.
- **Reason:** reproducible CI and local runs; small CPU torch wheel.
- **Alternatives:** uv lock file (adds a tool to CI); pyproject only (not pinned).

## 2026-12-04 · Smoke app uses the SPEC §5 backend mapping (gpu → Qwen2.5-1.5B)
- **Decision:** `space_smoke/app.py` uses `extractive` / `cpu` (Qwen2.5-0.5B on CPU) / `gpu` (Qwen2.5-1.5B on cuda) / `auto`, same as the real app. Model ids overridable by env.
- **Reason:** the smoke test exists to confirm CPU/RAM on ZeroGPU early (AC1.10); loading the real 1.5B model there tests the real memory case. AC1.10's "Qwen2.5-0.5B" is honoured for the local CPU runs.
- **Alternatives:** 0.5B everywhere (would not test the production RAM case).

## 2026-12-04 · ZeroGPU detection
- **Decision:** `auto` → `gpu` when `torch.cuda.is_available()` or env `SPACES_ZERO_GPU` is truthy (the variable the `spaces` package itself reads, `spaces/config.py`, spaces 0.53.0), else `cpu`.
- **Reason:** on ZeroGPU, CUDA is not visible outside `@spaces.GPU` at import time; the env var is the documented marker.
- **Alternatives:** import `spaces.config.Config` (needs `spaces` installed; it is optional).

## 2026-12-04 · Missing-hour rows
- **Decision:** after reindexing, missing hours have NaN OHLCV/volume fields, `number_of_trades` as nullable `Int64` `<NA>`, `close_time = open_time + 3,599,999` and `missing=True`. Duplicated `open_time` rows: keep the first, count logged.
- **Reason:** SPEC §6 / doc 02 §A4; never forward-fill.

## 2026-12-04 · Data-quality failures
- **Decision:** failing checks (exit non-zero): checksum, hour alignment, OHLC sanity, volume ≥ 0, taker-buy ≤ volume, cross-asset index alignment. Informational only (reported, never fail): rows, duplicates, missing hours / gaps, |log-return| > 15 % bars, first/last timestamps. Exceptions live in `configs/config.yaml` → `quality.exceptions` as `{check, symbol, reason}`.
- **Reason:** doc 02 §A4 says duplicates are logged, gaps expected, outliers kept.

## 2026-12-04 · Deploy workflow uploads a chosen folder with `hf upload`
- **Decision:** `deploy-space.yml` is `workflow_dispatch` only, with a `source` choice (`space_smoke` now; `app` added in M7), and runs `hf upload NeelSabharwal/tradelens-ai <dir> . --repo-type space` with `HF_TOKEN`. No `on: push`.
- **Reason:** SPEC AC7.2, owner runs deploys.
- **Alternatives:** git push to the Space remote (needs LFS handling).

## 2026-12-04 · M1 adversarial review outcomes
- **Decision:** fixed: (1) archives are hashed and parsed from the same bytes; (2) a build with failing quality checks writes the report but keeps the previous parquet; (5) split ranges are validated (ordered, disjoint, not inverted) before labelling; (6) the smoke app defaults to `auto` when `SPACES_ZERO_GPU` is set (SPEC §5: `gpu` on the Space via `auto`) and wraps only the `gpu` generate call with `@spaces.GPU`; (4a) the deploy job runs only from `refs/heads/main` and after typing `DEPLOY`.
- **Not changed:** (3) `.claude/settings.json` keeps `Bash(.venv/bin/python:*)`, because CLAUDE.md asks for "project commands via `.venv/bin/…`" on the allow list; the deny list still blocks `.env` reads, uploads, force-push, merges and `gh workflow run`. (4b) a protected GitHub environment with required owner approval is a repo-settings change → Q1.
- **Reason:** review findings; SPEC §5, AC1.10, AC7.2.

## 2026-12-04 · Smoke deploy needs the workflow on `main`
- **Decision:** the owner runs the smoke deploy after merging the M1 PR (GitHub only lists `workflow_dispatch` workflows that exist on the default branch, and the job is restricted to `main`).
- **Alternatives:** dispatch from the feature branch (needs the file on `main` anyway, and deploys unreviewed code).

## 2026-12-04 · Pin torch==2.13.0 for the Space (owner decision)
- **Decision:** `space_smoke/requirements.txt` pins `torch==2.13.0`; the M7 `app/requirements.txt` (T7.1) uses the same pin. Local/CI `requirements.txt` keeps `torch==2.15.0+cpu` (CPU only, never installed on the Space).
- **Reason:** 2.13.0 is the newest torch version the Hugging Face ZeroGPU docs list as supported; the earlier `torch>=2.8` would make the Space install 2.15, which is not on that list. Source: https://huggingface.co/docs/hub/spaces-zerogpu (owner, 4 Dec 2026). Still satisfies SPEC §5 (PyTorch ≥ 2.8).
- **Alternatives:** `torch>=2.8` (resolves to an unsupported 2.15); a range `>=2.8,<=2.13.0` (less reproducible).

## 2026-12-04 · Smoke app shows a redacted LLM error line to visitors
- **Decision:** on an LLM failure the smoke app shows `LLM error: <type>: <message>` (owner request, first line, ≤ 300 chars) with token-like values and URL credentials redacted; the full traceback goes only to stderr (Space logs, owner-only). Smoke app only; the M6 app shows no exception text.
- **Reason:** the owner needs the cause to diagnose the ZeroGPU failure (T1.11); the Codex stop-time review flagged raw exception text to logged-out visitors; CLAUDE.md forbids printing tokens.
- **Alternatives:** no UI line, logs only (owner asked for the line); unredacted line (could leak a token or URL credentials).

## 2026-12-04 · Deploy job runs in the protected `hf-space` environment (Q1 → B, owner)
- **Decision:** `deploy-space.yml` job has `environment: hf-space`. The owner creates the environment (deployment branches: `main` only) and moves `HF_TOKEN` into it. Required reviewers are unavailable for private repos on the free GitHub plan, so there is no approval click.
- **Reason:** owner chose Q1 option B; the token can only be used by deploys from `main`. Owner-approved deploys are dispatched by the owner or, since 4 Dec, by Claude on the owner's standing instruction.
- **Alternatives:** A (repo secret, no approval gate).
