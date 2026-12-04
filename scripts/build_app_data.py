"""Build daily equity curves for the selected train and validation backtests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from tradelens import backtest, baselines, guard, patterns
from tradelens.config import _REPO_ROOT, load_config

EQUITY_PATH = _REPO_ROOT / "artifacts/app/equity.parquet"


def main() -> None:
    cfg = load_config()
    splits = guard.check_splits(["train", "val"])
    cost = cfg["backtest"]["base_cost_bps"]
    selection_path = _REPO_ROOT / cfg["results"]["dir"] / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["selection_split"] != "val" or selection["cost_bps"] != cost:
        raise ValueError("selection.json must contain validation selections at the configured base cost")

    klines = guard.load_klines(cfg, splits)
    grid = {(pattern, patterns.params_id(params)): params for pattern, params in patterns.grid(cfg)}
    by_symbol = {
        symbol: bars.sort_values("open_time", ignore_index=True)
        for symbol, bars in klines.groupby("symbol", sort=False)
    }
    curves = []
    for winner in selection["selected"]:
        pattern, symbol, params_id = (winner[key] for key in ("pattern", "symbol", "params_id"))
        bars = by_symbol[symbol]
        signal = patterns.signal(bars, pattern, grid[pattern, params_id], cfg)
        for split in splits:
            strategy = backtest.run_backtest(bars, signal, split, cost, cfg)
            benchmark = baselines.buy_and_hold(bars, split, cost, cfg)
            hourly = pd.DataFrame({"strategy": strategy.returns, "buy_and_hold": benchmark.returns})
            hourly.index = pd.DatetimeIndex(
                pd.to_datetime(bars.loc[hourly.index, "open_time"], unit="ms", utc=True), name="time"
            )
            daily = (1 + hourly).cumprod().resample("1D").last()
            # Use the headline metrics for the endpoint, including their floating-point rounding.
            daily.loc[daily.index[-1], ["strategy", "buy_and_hold"]] = [
                1 + strategy.metrics["cum_return"],
                1 + benchmark.metrics["cum_return"],
            ]
            daily = daily.reset_index()
            curves.append(daily.assign(pattern=pattern, symbol=symbol, params_id=params_id, split=split))

    keys = ["pattern", "symbol", "params_id", "split", "time"]
    equity = pd.concat(curves, ignore_index=True)[[*keys, "strategy", "buy_and_hold"]]
    equity = equity.sort_values(keys, ignore_index=True)
    EQUITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=EQUITY_PATH.parent) as directory:
        staged = Path(directory) / EQUITY_PATH.name
        equity.to_parquet(staged, index=False)
        staged.replace(EQUITY_PATH)
    print(f"Wrote {len(equity):,} daily equity rows to {EQUITY_PATH.relative_to(_REPO_ROOT)}.")


if __name__ == "__main__":
    main()
