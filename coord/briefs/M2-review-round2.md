# Codex brief — M2 adversarial review, fix round 2 (last) — Tier: CRITICAL

Strongest model, highest effort. Tests that define done: the "round 2" tests at the end of `tests/test_review_fixes_m2.py` + the whole suite. Do NOT edit `tests/` or `configs/`.

1. **Labels must agree with dates.** `guard.load_klines`: after loading, recompute each row's split from `open_time` with `tradelens.data.assign_split(df["open_time"], cfg["splits"])` and raise `ValueError` if any loaded row's `split` label differs.
2. **Bars aligned, sorted, hourly.** `backtest.validate_bars(df)` also requires consecutive open_times exactly `HOUR_MS` apart (import from `tradelens.data`). `events.event_study` calls `validate_bars(df)` and requires `signal.index.equals(df.index)` (ValueError), after the guard check.
3. **Random timing matches the end state.** `baselines.random_positions(n_hours, n_trades, exposure_hours, rng, end_held=None)`: `None` = today's behaviour (unchanged draws for the same seed); `True` = the last run ends on the final bar; `False` = the final bar is flat. Raise `ValueError` if impossible. Uniform over the allowed arrangements (adjust the stars-and-bars draw: e.g. for `True` the trailing gap is 0; for `False` the trailing gap is ≥ 1). `random_timing` passes `end_held = bool(strategy.positions.iloc[-1] != 0)`.
4. **Canonical grid order.** `patterns.grid(cfg)` iterates a fixed order `("p1_sma_cross", "p2_zscore", "p3_donchian")` (only those present in cfg), keeping the in-pattern combination order. Unknown pattern keys in cfg → `ValueError`.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes, `.venv/bin/ruff check .` clean, then `make results` once (FREEZE unset); report which artifacts changed. Do not commit.
