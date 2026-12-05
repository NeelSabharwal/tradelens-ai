# Brief — Q2 option B: event-study bootstrap in 24-hour blocks (Tier: CRITICAL)

Owner decision (5 Dec 2026): the event-study bootstrap resamples **24-hour blocks of the split's hourly forward-return
series**, not blocks of 24 events.

## Goal
In `src/tradelens/events.py`:

1. Add `_hourly_block_resample(series: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray`:
   circular block bootstrap of `series` (length L) — draw `ceil(L / block)` start indices with `rng.integers(L, ...)`,
   take `block` consecutive values from each (wrapping modulo L), concatenate, truncate to L. `block = min(block, L)`.
2. Add `hourly_block_bootstrap_pvalue(series, positions, block, n_resamples, seed) -> float`:
   - `series` = the compact array of valid in-split forward returns at horizon h (NaNs already removed);
     `positions` = the event positions as indices into that compact array.
   - `uncond = series.mean()`; `observed = series[positions].mean() - uncond`.
   - For each of `n_resamples` resamples (`rng = np.random.default_rng(seed)`, one generator for the whole loop):
     `pseudo = _hourly_block_resample(series, block, rng)`; `stat = pseudo[positions].mean() - pseudo.mean()`;
     count extreme when `abs(stat) >= abs(observed)`.
   - Return `(1 + extreme) / (n_resamples + 1)`; return NaN if `series` or `positions` is empty.
   - A constant series must give exactly 1.0 (use `>=` with a tolerance-free comparison is fine there since all stats are 0).
3. In `event_study`, replace the `block_bootstrap_pvalue(excess, **settings["bootstrap"])` call with
   `hourly_block_bootstrap_pvalue(series, compact_positions, block=..., n_resamples=..., seed=...)` where
   `series = forward[valid]`, `compact_positions` maps `event_positions` into indices of `series`
   (e.g. `np.cumsum(valid) - 1` at the event positions), and the three numbers come from
   `settings["bootstrap"]` by name. Check `settings["bootstrap"].get("unit", "hours") == "hours"` and raise
   `ValueError` otherwise. Call it through the module attribute (plain `hourly_block_bootstrap_pvalue(...)` in the same
   module is fine — the test monkeypatches `events.hourly_block_bootstrap_pvalue`).
   Pass positions as a list or 1-D int array, sorted ascending.
4. Keep `block_bootstrap_pvalue` (unused by `event_study` now; other code/tests may import it). Update its docstring to
   say it is the earlier 24-event variant kept for comparison.
5. Update the `event_study` docstring to describe the hourly null.

NW p-values, `min_events`, row schema and everything else stay unchanged.

## Files
- In scope: `src/tradelens/events.py` only.
- Out of scope: `tests/`, `configs/` (already has `event_study.bootstrap.unit: hours`), everything else.

## Done
- `.venv/bin/python -m pytest -q tests/test_events_hourly_bootstrap.py tests/test_events.py` passes.
- `.venv/bin/python -m pytest -q -m "not slow"` passes; `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` clean.
- No look-ahead: the null uses only the split's own forward-return series (same data the observed mean uses).
- Do not commit.
