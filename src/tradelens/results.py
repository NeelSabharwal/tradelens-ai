"""Build reproducible backtest, baseline, and event-study artifacts."""

import fcntl
import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tradelens import backtest, baselines, events, guard, patterns, selection
from tradelens.config import _REPO_ROOT, config_hash, git_commit
from tradelens.data import sha256_file

_PATTERN_KEYS = ("pattern", "params_id", "grid_index", "symbol", "split")
_BACKTEST_KEYS = (*_PATTERN_KEYS, "cost_bps")
_BASELINE_KEYS = ("baseline", "symbol", "split", "cost_bps")
_RANDOM_METRICS = (
    "sharpe",
    "sharpe_percentile",
    "random_sharpe_median",
    "random_sharpe_p05",
    "random_sharpe_p95",
    "n_series",
    "n_trades",
    "exposure_hours",
    "seed",
)
_COLUMN_TYPES = (
    dict.fromkeys(("pattern", "params_id", "baseline", "symbol", "split"), pa.string())
    | dict.fromkeys(
        ("grid_index", "cost_bps", "n_hours", "n_trades", "n_series", "exposure_hours", "seed", "h", "n"),
        pa.int64(),
    )
    | {"too_few": pa.bool_()}
)


def cost_levels(cfg: dict) -> list[int]:
    """Return all configured costs, including the base cost, in ascending order."""
    return sorted({*cfg["costs"]["sensitivity_bps"], cfg["backtest"]["base_cost_bps"]})


def _random_metrics(df: pd.DataFrame, strategy: backtest.BacktestResult, split: str, cost_bps: int, cfg: dict) -> dict:
    comparison = baselines.random_timing(df, strategy, split, cost_bps, cfg)
    p05, median, p95 = np.percentile(comparison["sharpes"], [5, 50, 95])
    return {
        "sharpe": comparison["sharpe"],
        "sharpe_percentile": comparison["percentile"],
        "random_sharpe_median": median,
        "random_sharpe_p05": p05,
        "random_sharpe_p95": p95,
        **{key: comparison[key] for key in ("n_series", "n_trades", "exposure_hours", "seed")},
    }


def _compute_tables(klines: pd.DataFrame, splits: list[str], cfg: dict) -> dict[str, pd.DataFrame]:
    costs = cost_levels(cfg)
    base_cost = cfg["backtest"]["base_cost_bps"]
    grid = patterns.grid(cfg)
    strategy_rows, baseline_rows, random_rows, event_rows = [], [], [], []

    for symbol in cfg["data"]["symbols"]:
        df = klines.loc[klines["symbol"].eq(symbol)].sort_values("open_time", ignore_index=True)
        for grid_index, (pattern, params) in enumerate(grid):
            signal = patterns.signal(df, pattern, params, cfg)
            params_id = patterns.params_id(params)
            for split in splits:
                keys = {
                    "pattern": pattern,
                    "params_id": params_id,
                    "grid_index": grid_index,
                    "symbol": symbol,
                    "split": split,
                }
                runs = {cost: backtest.run_backtest(df, signal, split, cost, cfg) for cost in costs}
                strategy_rows.extend({**keys, "cost_bps": cost, **run.metrics} for cost, run in runs.items())
                random_rows.append(
                    {
                        **keys,
                        "cost_bps": base_cost,
                        **_random_metrics(df, runs[base_cost], split, base_cost, cfg),
                    }
                )
                event_rows.extend({**keys, **row} for row in events.event_study(df, signal, split, cfg))

        for split in splits:
            for cost in costs:
                for name, baseline in (("buy_and_hold", baselines.buy_and_hold), ("flat", baselines.flat)):
                    run = baseline(df, split, cost, cfg)
                    baseline_rows.append(
                        {"baseline": name, "symbol": symbol, "split": split, "cost_bps": cost, **run.metrics}
                    )

    return {
        "backtests": _sorted_table(strategy_rows, _BACKTEST_KEYS, backtest.METRIC_KEYS),
        "baselines": _sorted_table(baseline_rows, _BASELINE_KEYS, backtest.METRIC_KEYS),
        "random_timing": _sorted_table(random_rows, _BACKTEST_KEYS, _RANDOM_METRICS),
        "events": _sorted_table(event_rows, (*_PATTERN_KEYS, "h"), events.EVENT_KEYS[1:]),
    }


def _sorted_table(rows: list[dict], keys: tuple[str, ...], metrics: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[*keys, *metrics]).sort_values(list(keys), ignore_index=True)


def _write_parquet(path: Path, frame: pd.DataFrame, provenance: dict) -> None:
    schema = pa.schema([(name, _COLUMN_TYPES.get(name, pa.float64())) for name in frame.columns])
    metadata = {f"tradelens.{key}": str(value) for key, value in provenance.items()}
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    pq.write_table(table.replace_schema_metadata(metadata), path)


def _write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _publish(staged: Path, paths: dict[str, Path]) -> None:
    # Serialize writers and publish the manifest after the files it verifies.
    directory = os.open(staged.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        for path in paths.values():
            (staged / path.name).replace(path)
    finally:
        os.close(directory)


def run_results(cfg: dict, splits: Iterable[str] | None = None) -> dict[str, Path]:
    """Run the configured grid on authorized splits and write the results."""
    splits = guard.check_splits(splits or cfg["backtest"]["splits"])
    output = _REPO_ROOT / cfg["results"]["dir"]
    selection_path = output / "selection.json"
    settings = cfg["backtest"]
    fixed_selection = None
    if splits == ["test"]:
        fixed_selection = selection_path.read_bytes()
        document = json.loads(fixed_selection)
        if (
            document.get("selection_split") != "val"
            or settings["selection_split"] != "val"
            or document.get("cost_bps") != settings["base_cost_bps"]
            or not document.get("selected")
        ):
            raise ValueError("A test-only run requires an existing validation selection at the configured base cost")

    klines = guard.load_klines(cfg, splits)
    tables = _compute_tables(klines, splits, cfg)

    selection_split = settings["selection_split"]
    selected = []
    if selection_split in splits:
        backtests = tables["backtests"]
        # Restrict selection to its configured split, including in mixed-split runs.
        candidates = backtests.loc[backtests["split"].eq(selection_split)]
        winners = selection.select_params(candidates, cfg)
        selected = winners.astype(object).where(winners.notna(), None).to_dict(orient="records")

    provenance = {
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "seed": settings["random_timing"]["seed"],
    }
    data_path = cfg["data"]["processed_path"]
    # The loader sorts authorized history by symbol and open time.
    data_csv = klines.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    data_sha256 = hashlib.sha256(data_csv.encode("utf-8")).hexdigest()
    paths = {name: output / f"{name}.parquet" for name in tables}
    paths["selection"] = selection_path
    paths["manifest"] = output / "manifest.json"

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp_dir:
        staged = Path(temp_dir)
        for name, table in tables.items():
            _write_parquet(staged / paths[name].name, table, provenance)
        staged_selection = staged / selection_path.name
        if fixed_selection is None:
            _write_json(
                staged_selection,
                {
                    "provenance": provenance,
                    "selection_split": selection_split,
                    "cost_bps": settings["base_cost_bps"],
                    "selected": selected,
                },
            )
        else:
            staged_selection.write_bytes(fixed_selection)
        files = {path.name: sha256_file(staged / path.name) for name, path in paths.items() if name != "manifest"}
        _write_json(
            staged / paths["manifest"].name,
            {
                "provenance": provenance,
                "splits": splits,
                "data_path": str(data_path),
                "data_sha256": data_sha256,
                "files": files,
            },
        )
        _publish(staged, paths)
    return paths
