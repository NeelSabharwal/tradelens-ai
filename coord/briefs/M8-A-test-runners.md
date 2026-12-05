# Brief — M8-A one-time test runner, RAG and classifier test scoring, test-run CLI, GPU timing log (T8.1–T8.4; Tier: CRITICAL — held-out test integrity)

Read first:
- SPEC §1 (targets) and AC8.1–AC8.4;
- `docs/research/04_evaluation_roadmap_handoff.md` §1.2–§1.4 and §2;
- `src/tradelens/guard.py`, `rag_eval.py` (`load_test_questions` is the ONLY reader of the held-out RAG questions), `intents.py` (`load_hard`, `load_dataset`), `intent_models.py` (`metrics`, `mean_sd`, baselines, `IntentClassifier`), `results.py`, `regimes.py`, `cards.py`, `ask.py`, `llm.py`;
- `scripts/run_results.py`, `scripts/run_regimes.py`, `scripts/build_cards.py`, `scripts/build_chunks.py`, `scripts/build_index.py`, `scripts/build_app_data.py`, `scripts/intent_report.py`.

Tests that define done:
- `tests/test_m8.py` (read it fully);
- the last test in `tests/test_app.py` (GPU timing);
- existing guards: `tests/test_rag_test_set.py::test_no_source_file_reads_test_set_outside_guarded_loader` (no file in `src/` except `rag_eval.py`, and none in `scripts/`, may contain the string `rag_test`) and `tests/test_intents.py` (no source may mention the hard-set file or key except the allowed loader).

## Design (decided)
1. **`src/tradelens/testrun.py`**
   - `RerunRefused(RuntimeError)`.
   - `start(cfg, name, *, root=_REPO_ROOT) -> dict`:
     - Calls `guard.require_frozen(f"Test run {name!r}")`.
     - Reads the JSONL log at `root / cfg["eval"]["test_run_log"]` (missing means empty) and counts `n_prev` = previous entries with this name.
     - If `n_prev > 0`, the run is allowed only when `os.environ.get("TRADELENS_RERUN") == name` and `root/coord/DECISIONS.md` contains at least `n_prev` lines matching `Re-run approved: <name>` (word boundary after the name). Otherwise raise `RerunRefused`, with a message telling the owner what to add.
     - Returns `{"name", "timestamp" (UTC, format %Y%m%dT%H%M%SZ), "config_hash", "git_commit", "seeds" (cfg seeds list or [42, 43, 44])}`.
   - `finish(cfg, run, payload, *, root=_REPO_ROOT) -> Path`:
     - Writes `root / cfg["eval"]["results_dir"] / f"{name}_{timestamp}.json"` = `{"provenance": run, "payload": payload}` (indent 2, sorted keys, `default=str`).
     - Then appends one JSON line `{name, timestamp, path (relative to root), config_hash, git_commit}` to the log.
     - Creates parent dirs. Never overwrites an existing result file; raise if one exists.
2. **`src/tradelens/rag_scoring.py`**
   - The file must NOT contain the string `rag_test`.
   - `GRADES = ("correct", "partial", "wrong", "invented_number")`.
   - `numeric_match(answer, cards) -> bool`: True iff the answer has ≥ 1 number and every number is in the numbers of the cards it cites. Use `ask._numbers` and `ask._CITATION`; only `TL-RESULTS-*` IDs cited in the answer and present in `cards` count.
   - `score_questions(questions, pipeline, retrieve, k) -> {"rows", "summary"}`. Per question:
     - `pipeline.answer(question)` → `mode`, `answer`, `refused = mode == "refused"`;
     - `citations`: the IDs cited in the answer, in order, deduplicated;
     - `citations_valid`: every cited ID is in the result's source IDs or card IDs;
     - for answerable items: `retrieve(question, k)` → `ranked`, `hit_at_4`, `rank` (1-based or None), and `rr` (via `rag_eval.hit_at_k` and `reciprocal_rank`).
     - Summary keys exactly as the test checks: `hits_at_4`, `n_answerable`, `mrr` (mean over answerable), `correct_refusals`, `n_unanswerable`, `false_refusals`, `answers_with_citations`, `answers_with_valid_citations`.
   - `score_results_questions(rq, pipeline) -> {"rows": [{id, question, mode, answer, cards, numeric_match}], "summary": {"numeric_match", "n"}}`.
   - `write_grading_sheet(questions, rows, path)`: CSV columns `id, question, key_points (" | " joined), mode, answer, citations (space-joined), grade (empty), notes (empty)`, one row per question in question order.
3. **`src/tradelens/classifier_eval.py`**
   - It must not mention the hard-set file name or config key: it receives DataFrames.
   - `ERROR_TYPES = ("model_error", "ambiguous")`.
   - `classifier_table(models: dict[str, Callable[[list[str]], list[str]]], t1: DataFrame, hard: DataFrame | None, classes) -> DataFrame`, columns in this order:
     - `model`, `t1_accuracy`, `t1_macro_f1`, `t2_macro_f1`, `t3_oos_recall`, `t2_n`;
     - then the per-class T2 F1 columns `f1_<class>`.
     - Use `intent_models.metrics`. With `hard is None`, the T2/T3 columns are NaN and `t2_n` is 0.
   - `write_error_sheet(hard, preds, path)`: CSV `id, text, label, pred, error_type` (empty), only the rows where pred != label.
4. **`scripts/run_test_eval.py {quant,rag,classifier}`**
   - argparse with the three subcommands named in `--help`.
   - Each subcommand calls `testrun.start` first. On `guard.SealedSplitError` or `testrun.RerunRefused`, print the message to stderr and exit 2. Nothing is written in that case.
   - After the freeze, each one runs exactly once and calls `testrun.finish` with a payload of output paths and summary numbers:
     - **quant:** `results.run_results(cfg, ["test"])` and `regimes.run_regimes(cfg, ["test"])` (check how they take splits). Then build the test cards (`cards.py`, as `scripts/build_cards.py` does).
     - **rag:**
       - Set `ask.card_split = "test"` in the in-memory cfg.
       - Rebuild chunks and index with the test cards (as `scripts/build_chunks.py` and `build_index.py` do), into the configured paths.
       - Build the app pipeline with `llm.make_classifier`, `llm.make_retriever`, and `llm.make_generate(cfg, backend)`. `--backend` defaults to `auto`, via `llm.configured_backend`.
       - Load the questions with `rag_eval.load_test_questions(cfg)` and score them with `rag_scoring.score_questions`. Score R1–R5 from `cfg["eval"]["results_questions"]` with `score_results_questions`.
       - Write the grading sheet to `cfg["eval"]["grades_dir"]/rag_grading.csv`.

       Do not write the literal string `rag_test` anywhere in the script, including variable names and comments.
     - **classifier:**
       - T1 = `intents.load_dataset(cfg, ["test"])`.
       - T2 = the hard set via the existing guarded loader in `intents.py`. If the hard set has no rows, T2 is None and the payload notes that.
       - Models: B0–B3 retrained on train as `scripts/run_intent_baselines.py` does; B4 zero-shot with the configured prompt models (`--skip-prompt` to skip it); the fine-tuned seeds from the local checkpoints, if present.
       - Output: `classifier_table`, the seeds' mean ± sd via `mean_sd`, the T7 latency read from `artifacts/intents/latency.json`, and the error sheet for the first FT seed at `grades_dir/classifier_errors.csv`.

       Keep this script free of the hard-set filename and config key; if the existing intents guard test forbids calling the loader from scripts, add a thin function in `intents.py` and call that.
   - Factor shared helpers rather than copying the existing scripts' code. No test-split code runs in CI: the tests only cover the refusal path and `--help`.
5. **`app/app.py`**: in `_GpuPipeline.answer`, time the `gpu_stage` call with `time.perf_counter()` and print `tradelens: gpu_stage seconds=<x.x>` to stderr after it returns or raises. No question text.
6. **`eval/grades/README.md`**: the grading rubric from doc 04 §1.4:
   - correct = all key points;
   - partial = some;
   - wrong = contradicts;
   - invented_number = any number not in a source or card.

   It also gives the T8 labels (model_error vs ambiguous) and says that the owner fills these sheets by hand.

## Out of scope
- `tests/`, and `configs/` (I added `eval.results_dir`, `test_run_log`, `results_questions`, `grades_dir`).
- `eval/results_questions.yaml`.
- Running anything on the test split.
- The protected files.

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes.
- `.venv/bin/ruff check .` is clean; format only the files you touch.
- `git status` shows no new files under `eval/results/` and no `eval/grades/*.csv`.

Do not commit. Report the changed files and the test output.
