# Codex brief: M4 review fixes (round 1). Tier: CRITICAL

Done when the new tests in `tests/test_intent_models.py` (section "review round 1") pass, plus the full suite (`-m "not slow"`), `ruff check .` and `ruff format --check` on changed files.
Do not edit `tests/`, `configs/` or `data/`. Never open `eval/rag_test.yaml` or `data/intents/hard.csv`. Do not commit.

1. **B4 parsing** (`PromptClassifier`):
   - strip whitespace, surrounding `*`, `` ` ``, quotes and trailing `.`/`:`, then lowercase;
   - the result must equal exactly one class name, in ASCII (no Unicode casefold tricks);
   - anything else returns the fallback label.
2. **B1 rules** (`KeywordBaseline`): the `out_of_scope` rules run before the pattern rules and catch:
   - take-profit/stop-loss level advice for "my position";
   - "expected … price next week/tomorrow/by <day>";
   - "where will … trade/be by …".
   Keep the existing tests green: historical research questions about patterns must not become `out_of_scope`.
3. **Data-size curve** (`subsample_groups(df, n, seed)`): select whole groups **stratified by label**. Round-robin over classes in a seeded order, one whole group at a time, until the row count reaches `n`, so that every class is present whenever `n` ≥ 6 groups' worth of rows. `"all"` returns `df` unchanged. `intent_report.py` records the actual row and group count at each curve point.
4. **Latency** (`latency_queries(df, n, seed) -> list[str]`): fixed, class-balanced (n/6 per class), seeded sample. `train_classifier.py` uses it on val texts (50 → use 48), and `latency.json` records the per-class counts.
5. **Checkpoint provenance:**
   - `checkpoint_meta(cfg, dataset_sha256, seed)` returns `{config_hash, dataset_sha256, seed, train_groups_sha256?}` (at least the config hash, dataset sha and seed);
   - `write_checkpoint_meta(dir, meta)` writes `tradelens_meta.json`;
   - `check_checkpoint_meta(dir, cfg, dataset_sha256)` raises `ValueError` (mentioning "dataset" when the dataset sha differs) if the file is missing or anything differs.
   - `train_classifier.py` writes it next to the saved model; `intent_report.py` checks it before scoring.
6. **Colab notebook:** keep Colab's preinstalled CUDA torch. Install only the extra packages needed (e.g. `pip install -q sentence-transformers scikit-learn pyyaml pyarrow` plus `pip install -e . --no-deps` or `PYTHONPATH=src`). It must not contain `download.pytorch.org/whl/cpu` or `-r requirements.txt`.
