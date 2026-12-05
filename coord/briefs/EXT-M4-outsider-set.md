# Brief: EXT-M4, score the sealed outsider sets (Tier: CRITICAL, held-out test integrity)

Work in the worktree `/home/neelsabharwal/projects/tradelens-outsider` (branch `feat/outsider-set-scoring`).
It has no `.venv`: use `V=/home/neelsabharwal/projects/tradelens-ai/.venv/bin` and `PYTHONPATH=$PWD/src`, e.g.
`PYTHONPATH=$PWD/src nice -n 19 $V/python -m pytest -q -m "not slow" -p no:cacheprovider`.

Make `tests/test_outsider_set.py` pass and keep every other test green. The config keys `intents.outsider`,
`outsider_columns`, `outsider_ambiguous`, `outsider_ambiguous_columns` are already in `configs/config.yaml`.

## 1. `src/tradelens/intents.py`
- `load_held_out_outsider(cfg)` and `load_held_out_outsider_either(cfg)`: same pattern as `load_held_out_ambiguous`.
  `guard.require_frozen(path)` first, then `pd.read_csv(_REPO_ROOT / path, dtype=str, keep_default_na=False)`.
  (`_REPO_ROOT / absolute_path` returns the absolute path, which the fixture test relies on.)

## 2. `src/tradelens/classifier_eval.py`
- `classifier_table(..., ambiguous=None, outsider=None, outsider_ambiguous=None)`.
- Append the outsider texts, then the outsider-either texts, to the end of the single batch (after T1, hard, ambiguous).
  Each model is still called exactly once.
- New columns after `t2_either_n`, before the per-class F1 columns:
  `o_macro_f1`, `o_oos_recall`, `o_n`, `o_either_accuracy`, `o_either_n`.
  - `o_macro_f1` and `o_oos_recall` come from `intent_models.metrics(gold, preds, sorted(set(gold)))`, like T2.
  - `o_either_accuracy` uses `either_label_accuracy`.
  - Empty or None sets give NaN scores and n = 0.
- Every existing column must be byte-for-byte unchanged, including `t2_either_accuracy`, which must use only the
  ambiguous slice.

## 3. `scripts/run_test_eval.py` (`_classifier`)
- Load the sets with `intents.load_held_out_outsider(cfg)` and `intents.load_held_out_outsider_either(cfg)`.
- Pass them to `classifier_table`, using `None` when a set is empty.
- Add `"n_outsider"` and `"n_outsider_either"` to `summary`.
- Leave the `first_predictions` slice for the hard set unchanged, since the outsider texts come after it.
- Never write the names of the files or their config keys outside `intents.py`. The offenders test greps for
  `outsider.csv`, `outsider_ambiguous` and `["outsider"]`/`.get("outsider`.

## Rules
- Pytest only (`-m "not slow"`). Never set FREEZE=1 outside a monkeypatched test, and never open, print or read
  `data/intents/outsider*.csv`, `hard*.csv`, or `eval/rag_test.yaml`. Don't run the test-eval script.
- Out of scope: `tests/`, `configs/`, `data/`, `artifacts/`.

## Done
- The full `-m "not slow"` suite passes.
- `$V/ruff check .` is clean, and `$V/ruff format --check` passes on the changed files.
- Do not commit.
