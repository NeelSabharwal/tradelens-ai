# Codex brief — M2 adversarial review, fix round 1 — Tier: CRITICAL

Strongest model, highest effort. Tests that define done: `tests/test_review_fixes_m2.py` (new) + the whole suite. Do NOT edit `tests/` or `configs/`; if a test looks wrong, stop and say why.

Fix these findings (files in scope: `src/tradelens/{backtest,baselines,events,selection,results}.py`):
1. **FREEZE bypass (high).** `backtest.run_backtest`, `baselines.buy_and_hold`, `baselines.flat`, `baselines.random_timing`, `events.event_study` call `guard.check_split(split)` as their FIRST statement (before any frame access or validation).
2. **Row order.** `run_backtest` (and therefore the baselines) raises `ValueError` unless `df` has one symbol and strictly increasing `open_time`.
3. **Event windows.** An event at t with horizon h is eligible only if ALL rows t … t+h are in the requested split (not only the endpoints). Same rule for the unconditional mean.
4. **Manifest provenance.** `manifest.json` must not depend on rows the run was not allowed to read: keep the key `data_sha256`, but its value becomes the sha256 of a canonical serialisation of the loaded (authorised) rows (e.g. the loaded frame sorted by symbol/open_time written with `to_csv(index=False, float_format="%.17g")` or pyarrow IPC bytes — deterministic). Keep `data_path`.
5. **Selection is validation-only.** `selection.select_params` raises `ValueError` if `cfg["backtest"]["selection_split"] != "val"` (AC2.9).
8. **Newey-West.** `fit(cov_type="HAC", cov_kwds={"maxlags": h}, use_t=True)`.
9. **Random timing cost.** `random_timing` recomputes the strategy's Sharpe from `strategy.positions` and the split bar returns at the requested `cost_bps` (same formula as the random series) and uses it for the percentile; add key `sharpe` to the returned dict. `results.py` should take `sharpe` from this dict for the random-timing table.

Not in this round (logged as decisions/questions by the planner): FREEZE=1 path of `make results` (T8.1 one-time runner), bootstrap block unit.

Done = `.venv/bin/python -m pytest -q -m "not slow"` all pass, `.venv/bin/ruff check .` clean, then `make results` once (FREEZE unset) and report whether the artifact files changed. Do not commit.
