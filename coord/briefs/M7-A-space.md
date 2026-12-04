# Brief — M7-A self-contained Space folder, deploy workflow, README (T7.1, T7.3, T7.4; Tier: routine, but keep the sealed-split and secrets rules)

Read first:
- SPEC §5 (launch modes, hosting, owner ZeroGPU decision), AC7.1–AC7.4;
- `space_smoke/` (README front-matter pattern);
- `.github/workflows/deploy-space.yml` and `ci.yml`;
- `data/processed/DATA_LICENSE.md`, `data/corpus/manifest.csv` (licences);
- `docs/research/02_data_and_source_register.md` (link-only LX papers).

Tests that define done: `tests/test_space.py` (read it fully).

## Design (decided)
- `app/` holds the Space sources: `app.py` (exists), `requirements.txt`, `README.md` (Space card).
- `scripts/build_space.py` assembles a self-contained, host-agnostic folder that is uploaded as the Space root. The default output is `build/space`, which is git-ignored. `make space` runs it. The folder contains:
  - `app/*` files;
  - a vendored copy of `src/tradelens/*.py` as `tradelens/`;
  - `configs/config.yaml`;
  - only the prepared files the app reads, at the same relative paths:
    - chunks, FAISS index + `.sha256`;
    - the cards of `ask.card_split`, plus the cards `index.json`;
    - results parquet files + `selection.json`;
    - `regimes/per_regime.parquet`, `regime_share.parquet`, `centroids.parquet`, `pca.png`;
    - `artifacts/app/equity.parquet`;
    - `data/corpus/manifest.csv`;
    - `data/processed/DATA_LICENSE.md`;
    - `data/intents/dataset.csv` (for the classifier provenance check).

  It never includes raw data, `data/processed/klines_1h.parquet`, `models/`, eval files, `hard.csv`, `rag_test`, or any `-TEST` card unless FREEZE=1. Use `guard` for the card split. Copy bytes exactly and skip `__pycache__`, so the output is reproducible. The function signature is `build_space(cfg, out: Path)`: it deletes and recreates `out`, but only when `out` lies under a temp dir or under `build/`; otherwise it refuses.
- `src/tradelens/config.py`: `_REPO_ROOT` resolves to `TRADELENS_ROOT` when that env var is set. Otherwise it is `parents[2]` when `parents[2]/configs/config.yaml` exists (repo layout), else `parents[1]` (vendored layout).
- `app/app.py`: keep its behaviour. Its `src/` insert only applies when the repo `src/` exists. In the staged folder, `tradelens` sits next to `app.py`.
- `classifier.hub_id` (I add it to the config as `null`): when it is set and the local `model_dir` is missing, `llm.make_classifier` downloads it with `huggingface_hub.snapshot_download` into the HF cache and loads it from there, subject to the same provenance check. When it is `null`, nothing is downloaded. Do not upload anything.
- `app/requirements.txt`, pinned for the Space:
  - `torch==2.13.0`;
  - `gradio` matching the local version (`6.33.0`);
  - `spaces`;
  - `transformers`, `sentence-transformers`, `faiss-cpu`, `numpy`, `pandas`, `pyarrow`, `pyyaml`, `scikit-learn`, `huggingface_hub`;
  - plus anything else the vendored `tradelens` imports at module level on the app path.

  Locally the root `requirements.txt` is used.
- `app/README.md` front-matter:
  - `title: TradeLens AI`
  - `sdk: gradio`
  - `sdk_version`: the local gradio version
  - `python_version: "3.12"`
  - `app_file: app.py`
  - `license: other`
  - `short_description`
  - no hardware key

  The body says what the app does, and states "Historical research only. Not investment advice." It credits the market data (Binance Vision, CC BY-NC-SA 4.0, non-commercial) and the corpus licences from the manifest (counts per licence; LX papers are link-only and not included). It names the backends, the val in-sample note, and links the GitHub repo. No forecast or profit wording.
- `.github/workflows/deploy-space.yml`:
  - Add `app` to the `source` options and make it the default.
  - For `app`, a step runs `python scripts/build_space.py --out build/space` after installing `pyyaml pandas pyarrow`, or whatever the script needs; keep the script light.
  - Upload `build/space` instead of the folder name. `space_smoke` keeps working as before.
  - Still `workflow_dispatch` only, `main` only, `DEPLOY` confirm, `environment: hf-space`.
  - `HF_TOKEN` appears only in the upload step's env. Never echo it, and don't use `set -x`.
  - The upload's `--delete` patterns must also clear old app and artifact files, so the Space mirrors the folder.
- `README.md` (root; currently empty) covers:
  - what TradeLens is;
  - reproduce: `make setup` → `make data` → `make test` → `make results` → `make corpus` → `make eval`, or `make all`; check that the Makefile has an `all` target, and add it if missing, following SPEC §3: data → results → corpus → eval on train/val;
  - the Colab notebooks (`notebooks/train_classifier_colab.ipynb`, `notebooks/demo_share.ipynb`);
  - running the demo locally: `make app`, `make app-extractive`, `make app-share` / `python app/app.py --share`;
  - backends and env vars;
  - data and corpus licences (Binance Vision CC BY-NC-SA 4.0 non-commercial, corpus licences, link-only LX);
  - the demo link https://huggingface.co/spaces/NeelSabharwal/tradelens-ai;
  - "Not investment advice";
  - the hosting line: "Hosted as a ZeroGPU Space on the owner's Hugging Face PRO account (Gradio Spaces need a paid plan since mid-2026)";
  - the sealed test split / freeze rule, in one paragraph;
  - credits.

  No forecast or profit wording; the repo wording test scans the README.
- New `notebooks/demo_share.ipynb` (SPEC §5): it clones the repo, `pip install -r app/requirements.txt`, runs `python scripts/build_space.py --out build/space`, then `python build/space/app.py --share`. It must not contain tokens or personal data.

## Out of scope
`tests/`, `configs/` (I add `classifier.hub_id`), any upload or deploy, the M6 pipeline logic.

## Done
`.venv/bin/python -m pytest -q -m "not slow"` passes, except the two known Q5 tests (`test_keyword_fallback_on_real_chunks` and `test_gpu_retrieval_error_uses_keyword_fallback`). `.venv/bin/ruff check .` is clean; format only the files you touched. Run `make space`. Do not commit. Report the changed files, the size of the staged folder and the test output.
