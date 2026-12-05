# Brief — Q6: cost sensitivity and the full P1 grid in TL-RESULTS cards (Tier: CRITICAL — results cards)

Goal: the R1/R5 results questions (`eval/results_questions.yaml`) must be answerable from the cards. Make the new
tests in `tests/test_cards_sensitivity.py` pass. Keep `tests/test_cards.py` green.

## Changes (`src/tradelens/cards.py` only)
1. In `_pattern_lines`, after the "Event study" line, add one line per symbol block:
   `Cost sensitivity (selected params): 0 bps: Sharpe 1.23, cumulative return 45.6 %; 5 bps: Sharpe …; …`
   - Include every cost level present in the backtests table for that strategy and split, in ascending order.
   - Use `_ratio` for Sharpe and `_percent` for return, the same formatting as the headline lines.
   - `build_cards` keeps an all-costs backtest table (in addition to the existing card-cost one) and passes the rows in.
   - Raise `ValueError` if the card cost is missing from the strategy's cost rows.
2. For the P1 card (`p1_sma_cross`) only, after the symbol blocks and before the closing disclaimer, add:
   ```
   (blank line)
   Full parameter grid (12 bps per side):
   BTCUSDT n_fast=12,n_slow=48: cumulative return 12.3 %, Sharpe 0.45, max drawdown 20.1 %
   …
   ```
   - The cost is `cfg["cards"]["cost_bps"]`.
   - List every params_id × symbol row for the split at that cost.
   - Sort by symbol, then `grid_index`.
3. No new wording that trips `cfg["cards"]["forbidden"]`. No numbers that are not from the tables.

## Rules
- Do not run `make results`, `make cards` or anything else on real artifacts. Run pytest only. Never run anything on
  the test split, and never use FREEZE=1.
- Out of scope: `tests/`, `configs/`, `artifacts/`, everything else.

## Done
- `.venv/bin/python -m pytest -q -m "not slow"` passes.
- `.venv/bin/ruff check .` is clean, and `ruff format --check` passes on `cards.py`.
- Do not commit.
