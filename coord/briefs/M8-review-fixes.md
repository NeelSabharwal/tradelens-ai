# Brief — M8 adversarial-review fixes (Tier: CRITICAL — held-out test integrity)

Repo: `/home/neelsabharwal/projects/tradelens-m8` (a git worktree on `feat/m8-eval-tooling`).
Python: `../tradelens-ai/.venv/bin/python`, with **`export PYTHONPATH=$PWD/src` before every command**. Without it, the
editable install imports the other checkout.

The failing tests are the new ones at the end of `tests/test_m8.py` and `tests/test_m8_reports.py`, under
"M8 adversarial review fixes". Make them pass without editing tests.

**Never run anything on the 2025 test split.** Do not run `scripts/run_results.py`, `scripts/run_regimes.py`,
`scripts/run_test_eval.py` or `make results`/`regimes`/`cards` by hand. Run pytest only. Never touch
`eval/rag_test.yaml` or `data/intents/hard.csv`.

## Fixes
1. `testrun.require_freeze_answer(*, root=_REPO_ROOT)`. Raise `RerunRefused`, with a message containing "freeze", unless
   `coord/QUESTIONS.md` has a line matching `**Answer:** freeze` (case-insensitive on "freeze").
   `run_test_eval.main()` calls it inside the lock, before `start`.
2. `testrun.start` refuses (`RerunRefused`, with a message containing "config") when `cfg["eval"]` differs from the shipped
   `load_config()["eval"]`. Typical cases are a redirected ledger or a redirected results dir.
3. Re-run approval line: the regex must need the exact name followed by ` (owner, reason: <non-empty>)`, e.g.
   `- Re-run approved: rag (owner, reason: grading sheet lost)`. A bare `- Re-run approved: rag` or a different name
   such as `rag-draft` does not count. Update the `RerunRefused` message to show the required form.
4. `scripts/run_results.py` and `scripts/run_regimes.py`: if `test` is among the requested splits, refuse before any
   computation. Print a message naming `scripts/run_test_eval.py` to stderr and return 2, whatever FREEZE says.
5. `scripts/run_test_eval.py`: add `archive_cfg(cfg, run) -> dict`. It returns a deep copy with these paths all under
   `Path(cfg["eval"]["results_dir"]) / f"{run['name']}_{run['timestamp']}"`:
   - `results.dir`
   - `regimes.dir`
   - `cards.dir`
   - `retrieval.chunks_path`
   - `retrieval.index_path`

   Keep the paths relative, like the config. `cfg` itself must not be mutated. `_quant` and `_rag` use it, so held-out
   cards, chunks and index never overwrite shared `artifacts/`. `_rag` builds chunks from the test cards of the latest
   *logged* quant run's archive. It copies that archive's cards dir into its own archive (raising a clear error if there
   is none), and must not mutate the caller's cfg (it currently sets `cfg["ask"]["card_split"]` in place).
6. `targets.met_missed`: when `run_log` is given, use only result files whose `(name, timestamp)` is in the ledger.
   Ignore unlogged files.
7. `targets`: with zero cited answers (`answers_with_citations == 0`), `rag_citations` is "missed".
8. `targets`: if the classifier payload has `prompts_skipped: true`, `clf_beats_baselines` gets the status
   `"incomplete (B4 skipped)"` (value still reported).
9. `classifier_eval.classifier_table`: T2 macro-F1 averages over the classes present in the gold T2 labels only.
   Use `labels=sorted(set(gold))`.
10. `rag_scoring.score_questions`: a result with `reason == "retrieval_unavailable"` is an outage. Count it in
    `summary["errors"]`, never as a correct (or false) refusal. Add `errors` to the summary (0 when none).
11. Grading sheets per run:
    - `rag_scoring.grading_sheet_path(dir, timestamp)` returns `dir / f"rag_grading_{timestamp}.csv"`.
    - `write_grading_sheet` raises `FileExistsError` if the file exists. Open with mode `"x"`.
    - `_rag` uses `grading_sheet_path(..., run["timestamp"])`.
    - `targets.met_missed` reads the sheet that matches the latest rag run's timestamp.
    - Update `eval/grades/README.md`.
12. `scripts/build_report_tables.py`: also write `events.csv` and `events.md`, the event-study table from
    `artifacts/results/events.parquet`, train/val rows only, as already published.

Keep the existing tests green. Update docstrings and `--help` text where the behaviour changes.

## Done
- `PYTHONPATH=$PWD/src ../tradelens-ai/.venv/bin/python -m pytest -q -m "not slow"` passes in the worktree.
- `../tradelens-ai/.venv/bin/ruff check .` is clean, and `ruff format --check` passes on changed files.
- `git status` shows no changes under `artifacts/`.
- Do not commit. Report the changed files and the test output.
