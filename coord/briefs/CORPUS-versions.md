# Brief: reproducible corpus rebuilds (Tier: CRITICAL — licence-compliant corpus build)

Goal: make `tests/test_corpus_versions.py` pass, and keep everything else green (including `tests/test_corpus.py`).

## Rules
- Don't edit tests, SPEC, configs or protected files.
- Never open `eval/rag_test.yaml`, `data/intents/hard*.csv`, `data/intents/outsider*.csv` or `eval/redteam.csv`.
- Don't run scripts or touch the network; don't commit.

## `src/tradelens/corpus.py`, `build_corpus`
- Before writing, read the existing manifest at `cfg["corpus"]["manifest"]`, if it exists, into `{id: row}`. Use `csv.DictReader`, and treat a missing or unreadable file as empty.
- For each fetched document with a previous row:
  - same `sha256` → set the new row's `resolved_version` to the previous row's `resolved_version`;
  - different `sha256` → keep the new version and append the id to `changed`.
- A document with no previous row is not "changed".
- Return `"changed": sorted(changed)` in the result dict, alongside the existing keys.
- Licence checks, ordering, the LX rule and the atomic write are unchanged.

## `scripts/build_corpus.py`
- After the core-documents line, if `result["changed"]` is non-empty, print `changed since the recorded manifest: <ids comma-separated>`. Exit code stays 0.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean.
