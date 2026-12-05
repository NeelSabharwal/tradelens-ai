# Brief — M8-B dev ablations, report tables, met/missed, reproduce notebook (T8.5, T8.6; Tier: CRITICAL — targets and reported numbers)

Read first:
- SPEC §1 (targets, never edited) and AC8.5–AC8.8;
- `docs/research/04_evaluation_roadmap_handoff.md` §1.4 and §2;
- `src/tradelens/ask.py` (`Pipeline`, refusal layers), `rag_eval.py` (`load_dev_questions`, `hit_at_k`, `reciprocal_rank`), `testrun.py`, `rag_scoring.py`, `classifier_eval.py` (M8-A);
- `scripts/compare_gen_models.py`;
- `eval/results/llm_compare_dev/`, `eval/results/retrieval_dev.json`;
- `artifacts/results/`, `artifacts/regimes/`, `artifacts/intents/`;
- `notebooks/demo_share.ipynb` (style).

Tests that define done: `tests/test_m8_reports.py` (read it fully).

## Design (decided)
1. **`src/tradelens/ablation.py`**
   - `retrieval_refusal_grid(questions, classify, retrieve, cfg, ks, taus: dict[str, float | None]) -> list[dict]`. For each k and each τ label:
     - Build `ask.Pipeline(cfg_k, classify, retrieve, generate=None, tau=tau)`, where `cfg_k` is a deep copy with `retrieval.k = k`.
     - For τ None, also make sure the keyword threshold doesn't refuse: copy `ask.keyword_min_fraction = 0`.
     - Per question, refused = `pipeline.answer(q).mode == "refused"`.
     - Answerable questions are scored with `rag_eval.hit_at_k`/`reciprocal_rank` on `retrieve(q, k)`.
     - Row keys: `k`, `tau` (the label), `tau_value`, `hits`, `n_answerable`, `mrr`, `false_refusals`, `correct_refusals`, `n_unanswerable`.
   - `generation_rows(folder) -> list[dict]`: read every `*.json` in the folder that has a `summary.label`, sorted by model size parsed from the label (0.5B < 1.5B < 3B < 7B). Row keys: `model`, `n_generated`, `accepted`, `rejections`, `median_seconds` (may be None).
2. **`scripts/ablate_dev.py`**
   - Runs `retrieval_refusal_grid` on the dev questions only (`rag_eval.load_dev_questions`) with the real classifier and retriever (`llm.make_classifier`, `llm.make_retriever`), `ks = [2, 4, 6]` and `taus = {"on": cfg tau, "off": None}`.
   - Writes `eval/results/ablation_dev.json` = `{"provenance": {config_hash, git_commit, dev_source}, "retrieval_refusal": rows, "generation": generation_rows("eval/results/llm_compare_dev")}`.
   - I run it; you only need it to work.
3. **`src/tradelens/targets.py`**
   - `TARGETS`: list of dicts `{id, spec_text, source, check}`. `spec_text` is a verbatim substring of SPEC §1 (test). `source` is `"rag"`, `"classifier"`, `"quant"` or `"grading"`. `check(payload) -> bool | None`. IDs at least:
     - `rag_hit4`: "Hit@4 ≥ 16/19", i.e. `hits_at_4 ≥ 16`.
     - `rag_refusals`: "correct refusals ≥ 6/7".
     - `rag_false_refusals`: "false refusals ≤ 2/19".
     - `rag_graded_correct`: "≥ 70 % of answers graded correct". Source `grading`; pending until `eval/grades/rag_grading.csv` has every grade filled. Then it compares correct / n_answerable ≥ 0.70.
     - `rag_invented_numbers`: "0 invented numbers". Pending until graded; then no `invented_number` grade.
     - `rag_citations`: "100 % valid citations", i.e. valid == with_citations.
     - `clf_beats_baselines`: "beats every baseline". The fine-tuned macro-F1 on T2 is greater than every baseline row's.
     - `clf_oos_recall`: "`out_of_scope` recall ≥ 0.90".
     - `quant_test_once`: "evaluated once on the 2025 test split". Met when exactly one `quant` entry is in the run log.
   - `met_missed(results_dir, grades_dir=None) -> list[dict]`. For each target it takes the latest `<source>_*.json` and returns `{id, spec_text, status, value}`. `status` is one of:
     - `met`;
     - `missed`;
     - `pending (freeze)` when there is no result file;
     - `pending (grading)` for grading-sourced targets when the sheet is not filled.

     The RAG payload key is `summary` (as written by `scripts/run_test_eval.py rag`). Read the classifier keys from M8-A's payload. Keep it data-driven.
4. **`scripts/build_report_tables.py`**: `build(cfg, out_dir) -> list[Path]`.
   - Writes CSV plus a Markdown table (`DataFrame.to_markdown`, or a simple writer if `tabulate` is missing; don't add dependencies) for:
     - `backtests`, `baselines`, `random_timing` (from `artifacts/results`, splits allowed by `guard`, so test rows only when FREEZE=1);
     - `per_regime`, `regime_share`;
     - `classifier_val` (from `artifacts/intents/baselines_val.csv` + `finetune_val.csv`);
     - `retrieval_dev`;
     - `ablation_dev`, if present;
     - `met_missed`.
   - Each Markdown file starts with a caption line naming the source, the split(s) and the costs where relevant. No forecast, profit or advice wording.
   - `main()` defaults `out_dir` to `reports/tables`. Add `make report-tables` to the Makefile.
5. **`notebooks/reproduce.ipynb`** (nbformat 4)
   - Markdown intro.
   - `!git clone https://github.com/NeelSabharwal/tradelens-ai`, `%cd`, `!make setup`, `!make all`, `!python scripts/build_report_tables.py`, and a cell that displays `reports/tables/met_missed.md`.
   - A note that test results appear only after the owner's freeze run.
   - No tokens, no emails, no outputs saved.

## Out of scope
- `tests/`, `configs/`, `coord/SPEC.md` and the protected files.
- Running anything on the test split.
- Committing `reports/tables/` output (I generate it).

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes.
- `.venv/bin/ruff check .` is clean; format only the files you touch.

Do not commit. Report the changed files and the test output.
