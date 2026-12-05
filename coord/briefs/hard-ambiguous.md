# Brief: ambiguous hard-set questions, sealed and scored separately (Tier: CRITICAL, held-out integrity)

Owner decision (5 Dec 2026): questions whose label is genuinely ambiguous live in `data/intents/hard_ambiguous.csv`
(`id,text,label_a,label_b`). A prediction is correct if it equals either label. This accuracy is reported **next to** the
T2 metrics and is **never** merged into T2 macro-F1 or out-of-scope recall.

**Never open, print or read the rows of `data/intents/hard.csv` or `data/intents/hard_ambiguous.csv`. Never run
`scripts/run_test_eval.py` or anything with FREEZE=1.** Run pytest only.

## Changes
1. `src/tradelens/intents.py`: add `load_held_out_ambiguous(cfg) -> pd.DataFrame`. It calls
   `guard.require_frozen(cfg["intents"]["hard_ambiguous"])`, then reads the CSV with `dtype=str, keep_default_na=False`.
   It is the only place that names the file or its config key.
2. `src/tradelens/classifier_eval.py`:
   - Add `either_label_accuracy(ambiguous: pd.DataFrame, preds) -> float`, the fraction where the prediction equals
     `label_a` or `label_b`. Raise `ValueError` on a length mismatch, and return NaN for an empty set.
   - `classifier_table(..., ambiguous: pd.DataFrame | None = None)` adds the columns `t2_either_accuracy` (NaN when
     absent) and `t2_either_n` (0 when absent).
   - Texts go into one predict call in the order T1, then hard, then ambiguous.
   - T1 and T2 metrics are computed on their own slices exactly as now, so they are unchanged by the ambiguous rows.
   - Don't use the substring `hard_ambiguous` in this module; the parameter is `ambiguous`.
3. `scripts/run_test_eval.py` (`_classifier`):
   - Load the set via `intents.load_held_out_ambiguous(cfg)` and pass it as `ambiguous=` when it has rows.
   - Fix `predict_checkpoint`'s captured predictions so the T8 error sheet receives only the single-label hard rows
     (`labels[len(t1) : len(t1) + len(hard)]`).
   - Add `"n_either": len(ambiguous)` to the summary.
   - This module must not contain the substring `hard_ambiguous` either: name local variables `ambiguous`.
4. `scripts/build_report_tables.py` / `targets.py`: no target changes. If the classifier table is rendered, the new
   columns simply appear.

## Files
- In scope: the three files above (plus `build_report_tables.py` only if it needs a column list update).
- Out of scope: `tests/`, `configs/`, `coord/`, `data/`.

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes (including `tests/test_hard_ambiguous.py`, `tests/test_m8*.py`,
  `tests/test_intents.py`).
- `.venv/bin/ruff check .` is clean, and `ruff format --check` passes on the changed files.
- Do not commit.
