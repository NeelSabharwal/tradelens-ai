"""Build daily equity curves for the selected backtests on authorized splits."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tradelens import backtest, baselines, guard, patterns
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config


def keep_existing_test(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Keep the published test curves when replacing the train and validation curves."""
    if old.empty:
        return new
    test = old.loc[old["split"].eq("test")]
    if test.empty:
        return new
    return pd.concat([new.loc[~new["split"].eq("test")], test], ignore_index=True)


def main() -> None:
    cfg = load_config()
    cost = cfg["backtest"]["base_cost_bps"]
    equity_path = _REPO_ROOT / cfg.get("app", {}).get("equity_path", "artifacts/app/equity.parquet")
    old_test = (
        pd.read_parquet(equity_path, filters=[("split", "==", "test")]) if equity_path.exists() else pd.DataFrame()
    )
    splits = ["train", "val"]
    if old_test.empty and guard.is_frozen():
        splits.append("test")
    splits = guard.check_splits(splits)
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
    equity = keep_existing_test(equity, old_test)
    table = pa.Table.from_pandas(equity, preserve_index=False)
    provenance = {"config_hash": config_hash(cfg), "git_commit": git_commit(), "base_cost_bps": cost}
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), b"tradelens": json.dumps(provenance).encode()}
    )

    equity_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=equity_path.parent) as directory:
        staged = Path(directory) / equity_path.name
        pq.write_table(table, staged)
        staged.replace(equity_path)
    print(f"Wrote {len(equity):,} daily equity rows to {equity_path.relative_to(_REPO_ROOT, walk_up=True)}.")


if __name__ == "__main__":
    main()
