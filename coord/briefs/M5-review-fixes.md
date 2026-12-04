# Brief — M5 review round 1 fixes (Tier: CRITICAL)

Context: adversarial review of `feat/m5-regimes` (T5.1–T5.5). Tests for every fix are already written
(`tests/test_regimes.py` and `tests/test_cards.py`, sections "review round 1"). Do not edit `tests/` or `configs/`.

## Files in scope
- `src/tradelens/regimes.py`, `src/tradelens/cards.py`, `scripts/run_regimes.py`, `scripts/build_cards.py` (only if needed).

## Out of scope
- `tests/`, `configs/`, `coord/`, `eval/`, `data/`, results engine (`results.py`, `backtest.py`) except calling their public functions.

## Fixes
1. **Split-local turnover** (`per_regime_table`): compute weights/turnover/costs on the split's bars only, so the first
   in-split bar starts flat (entry cost charged), exactly like the headline backtest. Never let a train position carry into val.
2. **Block bootstrap CI** (`_mean_ci` / per_regime): moving/contiguous-block bootstrap of the hourly series *within one
   symbol and split*, resampling aligned pairs (R_t, regime_{t-1}) in contiguous blocks of `ci.block` hours, then taking the
   regime's mean in each resample. Seeded (`ci.seed`), `ci.n_resamples`, percentile CI at `ci.level`. If the series has
   fewer than 2 full blocks, ci_low/ci_high = NaN.
3. **f5** = ln(qv_4[t] / median(qv_4 over the prior `relvol_median_h`... window ending at t-1)) — the median window must
   exclude t (shift by one). See `test_features_hand_computed`.
4. **Run length across gaps**: `median_run_length(labels, times=None)`; when `times` (ms) is given, a run also ends where
   consecutive times differ by more than 1 h. Use it (with open_time) in the K-selection table / gate, per symbol.
5. **Cards reject bad selections**: `build_cards` raises `ValueError` mentioning "selection" when `selected` is missing or
   empty, and a `ValueError` naming the split when a selected strategy has no row for a requested split (backtests,
   random timing, events or buy-and-hold). No KeyError leaks.
6. **Table-sourced metadata**: per_regime rows carry `cost_bps` and `ci_level`. Cards print the CI level from the table
   (`f"{level*100:g} %"`) and raise `ValueError` (mention "cost") if the table cost ≠ card cost. Too-few-events lines print
   the actual n: `too few events (n = {n} < {min_events})`.
7. **Regimes card**: add `bh_mean_return` to per_regime = mean *gross* buy-and-hold simple return over the same attributed
   hours. Regime rows end with `, buy-and-hold {bps} bps`. The REGIMES card header's `Baseline:` line says e.g.
   `Baseline: buy-and-hold gross mean hourly return in the same hours` (no random timing), and `Hours:` shows the attributed
   hours per symbol (sum of `hours` over regimes for one pattern), e.g. `Hours: BTCUSDT 8783, ETHUSDT 8783`.
8. **Labels**: pattern cards print `Params (selected on val): …` and `Event study (24 h): mean gross forward log return …`.

Keep: no look-ahead, train-only fitting, byte-identical reruns, provenance, the `guard.check_splits` sealed-test guard,
forbidden-wording check, and every number in a card a rendering of a table value.

## Done
`.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean (format only files you touched).
Do not commit. Report changed files and test output.
