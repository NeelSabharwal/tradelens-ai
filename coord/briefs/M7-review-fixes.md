# Brief — M7 adversarial-review fixes (Tier: CRITICAL — sealed test split, licence compliance)

Tests that define done: the "M7 adversarial-review fixes" section at the end of `tests/test_space.py` (read it fully), plus the whole suite.
Already done by Claude (do not redo): `classifier.hub_revision` in `configs/config.yaml`, `data/corpus/LICENSES/{Apache-2.0,MIT}.txt`, Makefile `all`, README reproduce steps.

## Changes
1. **Intent questions out of the Space** (`scripts/build_space.py`, `src/tradelens/llm.py`)
   - Stop copying `cfg["intents"]["dataset"]`. Write `<dataset>.sha256` into the staged folder instead: the hex SHA-256 from `tradelens.data.sha256_file` and a newline.
   - In `llm.make_classifier`, use `sha256_file(dataset_path)` when the CSV exists. Otherwise read the digest from `<dataset>.sha256` when that exists. If neither exists, use the keyword rules. Keep the provenance check otherwise unchanged.
2. **Pinned Hub revision** (`llm.py`, `intent_models.py`)
   - Call `snapshot_download(repo_id=hub_id, revision=settings.get("hub_revision"), token=False)`.
   - Add `hub_revision` to `intent_models._RUNTIME_ONLY_KEYS`, so the training-config hash and the published checkpoint's meta still match.
3. **Sealed-row guard** (`build_space.py`)
   - Add `check_no_sealed_rows(path: Path, cfg) -> None` for Parquet files. If `FREEZE` is set, do nothing; use `guard` to read it, the way `check_split` does. Otherwise raise `ValueError` with "sealed" in the message when any of these holds:
     - a `split` column contains `"test"`;
     - any datetime column (tz-aware or naive; treat naive as UTC) has a value ≥ `cfg["splits"]["test"]["start"]`;
     - a `doc_id` or `chunk_id` column has a value matching `-TEST\b`.
   - Call it on every staged `.parquet` before anything is deleted or copied.
4. **Licence texts** (`build_space.py`)
   - Copy every file in `data/corpus/LICENSES/` into the staged folder at the same path.
   - Add one line to the `app/README.md` credits saying the licence texts are under `data/corpus/LICENSES/`.
5. **Config root** (`src/tradelens/config.py`)
   - `TRADELENS_ROOT` still wins.
   - Otherwise, use the repo layout (`parents[2]`) only when `parents[1].name == "src"` and `parents[2]/configs/config.yaml` exists.
   - In every other case, use `parents[1]` (vendored).
6. **Only the shipped config** (`build_space.py`)
   - `build_space` raises `ValueError` with "config" in the message, before touching `out`, when `cfg != load_config(DEFAULT_CONFIG_PATH)`. It still copies the file bytes.
   - `main()` passes `load_config()` as before, so a `TRADELENS_CONFIG` override that differs is refused.
7. **Safe `--out`** (`build_space.py`)
   - After a successful build, write a marker file `.tradelens-space` (fixed content, so the build stays reproducible) into `out`.
   - Delete an existing `out` only when it contains that marker or is an empty directory. Otherwise raise `ValueError` and leave it untouched.
   - Keep the existing path checks: the output must be under `build/` or the temp dir, and must not be a symlink.

## Out of scope
- `tests/` and `configs/`.
- `app/app.py`'s ZeroGPU wiring. Module-level `.to("cuda")` after `import spaces` is the documented ZeroGPU pattern, so it is not a finding.
- The deploy workflow, and any upload.

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes.
- `.venv/bin/ruff check .` is clean; format only the files you touch.
- `make space` succeeds, and `build/space` has no `dataset.csv`.

Do not commit. Report the changed files and the test output.
