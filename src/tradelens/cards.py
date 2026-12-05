"""Render reproducible TL-RESULTS cards from prepared result tables."""

import fcntl
import json
import math
import os
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from tradelens import guard, results
from tradelens.config import _REPO_ROOT, config_hash, git_commit
from tradelens.data import sha256_file

_PATTERNS = {"p1_sma_cross": "P1", "p2_zscore": "P2", "p3_donchian": "P3"}
_STRATEGY_KEY = ["pattern", "symbol", "params_id", "split"]
_NOTE = "Descriptive results for this period after costs; past behaviour does not indicate future results."
_SPLIT_LABELS = {
    "val": "val (in-sample: parameters were selected on this split)",
    "test": "test (out-of-sample)",
}


def forbidden_phrases(text: str, cfg: dict) -> list[str]:
    """Return configured phrases found in the text, in config order."""
    folded = text.casefold()
    return [phrase for phrase in cfg["cards"]["forbidden"] if phrase.casefold() in folded]


def _read_sources(
    directory: Path, names: tuple[str, ...], splits: list[str], hashes: dict[str, str], section: str
) -> dict:
    # Read and hash one published generation under the producer's directory lock.
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        sources = {}
        for name in names:
            path = directory / name
            if path.suffix == ".json":
                sources[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            else:
                filters = None if path.stem == "centroids" else [("split", "in", splits)]
                sources[path.stem] = pd.read_parquet(path, filters=filters)
            hashes[f"{section}/{name}"] = sha256_file(path)
        return sources
    finally:
        os.close(fd)


def _bps(value: float) -> str:
    """Small hourly returns in basis points (1 bp = 0.01 %)."""
    return f"{value * 10000:.1f} bps"


def _ratio(value: float) -> str:
    return f"{value:.2f}" if math.isfinite(value) else "unavailable"


def _percent(value: float) -> str:
    return f"{value * 100:.1f} %" if math.isfinite(value) else "unavailable"


def _header(card_id: str, split: str, hours: pd.Series, cfg: dict, *, regimes: bool = False) -> list[str]:
    start, end = (str(cfg["splits"][split][key]) for key in ("start", "end"))
    baseline = (
        "buy-and-hold gross mean hourly return in the same hours"
        if regimes
        else "buy-and-hold and random timing (same trades and exposure)"
    )
    counts = hours.unique()
    if len(counts) == 1 and not regimes:
        hours_text = str(int(counts[0]))
    else:
        hours_text = ", ".join(f"{symbol} {int(count)}" for symbol, count in hours.items()) or "unavailable"
    return [
        f"[{card_id}] (TradeLens results, {split} {start[:4]})",
        f"Split: {_SPLIT_LABELS.get(split, split)}",
        f"Period: {start} to {end}",
        f"Costs: {cfg['cards']['cost_bps']} bps per side",
        f"Baseline: {baseline}",
        f"Hours: {hours_text}",
    ]


def _pattern_lines(
    symbol: str,
    params: str,
    backtest: pd.Series,
    baseline: pd.Series,
    timing: pd.Series,
    event: pd.Series,
    cost_rows: pd.DataFrame,
    cfg: dict,
) -> list[str]:
    n = int(event["n"])
    min_events = int(cfg["event_study"]["min_events"])
    if bool(event["too_few"]) != (n < min_events):
        raise ValueError(f"events table was built with a different min_events threshold than {min_events}")
    if event["too_few"]:
        event_text = f"too few events (n = {n} < {min_events}) for mean gross forward log return"
    else:
        event_text = f"mean gross forward log return {_percent(event['mean'])} (n = {n})"
    sensitivity = "; ".join(
        f"{row.cost_bps} bps: Sharpe {_ratio(row.sharpe)}, cumulative return {_percent(row.cum_return)}"
        for row in cost_rows.sort_values("cost_bps").itertuples(index=False)
    )
    return [
        "",
        f"{symbol}",
        f"Params (selected on val): {params}",
        f"Cumulative return: {_percent(backtest['cum_return'])}",
        f"Sharpe: {_ratio(backtest['sharpe'])}",
        f"Max drawdown: {_percent(backtest['max_drawdown'])}",
        f"Trades: {int(backtest['n_trades'])}",
        f"Exposure: {_percent(backtest['exposure'])}",
        f"Buy-and-hold: cumulative return {_percent(baseline['cum_return'])}, Sharpe {_ratio(baseline['sharpe'])}",
        f"Random timing Sharpe percentile: {_ratio(timing['sharpe_percentile'])}",
        f"Event study ({int(event['h'])} h): {event_text}",
        f"Cost sensitivity (selected params): {sensitivity}",
    ]


def _regime_lines(centroids: pd.DataFrame, shares: pd.DataFrame, rows: pd.DataFrame) -> list[str]:
    # The centroids' k column stores zero-based labels, one row per fitted regime.
    lines = ["", f"K: {len(centroids)}"]
    share_by_regime = shares.set_index("regime")["share"]
    for centroid in centroids.sort_values("k").itertuples(index=False):
        lines.append(f"{centroid.name}: share {_percent(share_by_regime.get(centroid.k, math.nan))}")
    lines.append("")
    for row in rows.sort_values(["pattern", "symbol", "regime"]).itertuples(index=False):
        lines.append(
            f"{_PATTERNS[row.pattern]} {row.symbol}, {row.name}: "
            f"mean hourly return {_bps(row.mean_return)}, Sharpe {_ratio(row.sharpe)}, hours {int(row.hours)}, "
            f"{row.ci_level * 100:g} % CI [{_bps(row.ci_low)}, {_bps(row.ci_high)}], "
            f"buy-and-hold {_bps(row.bh_mean_return)}"
        )
    return lines


def build_cards(cfg: dict, splits: Iterable[str] | None = None) -> dict:
    """Write cards and a provenance index for the requested authorized splits."""
    splits = guard.check_splits(cfg["backtest"]["splits"] if splits is None else splits)
    hashes = {}
    source = _read_sources(
        _REPO_ROOT / cfg["results"]["dir"],
        ("backtests.parquet", "baselines.parquet", "random_timing.parquet", "events.parquet", "selection.json"),
        splits,
        hashes,
        "results",
    )
    cost = cfg["cards"]["cost_bps"]
    selection = source["selection"]
    if not selection.get("selected"):
        raise ValueError("selection.json must contain at least one selected strategy")
    if selection.get("selection_split") != "val" or selection.get("cost_bps") != cost:
        raise ValueError("selection.json must contain validation selections at the configured card cost")
    try:
        selected = {(row["pattern"], row["symbol"]): row["params_id"] for row in selection["selected"]}
    except KeyError as exc:
        raise ValueError(f"selection.json strategy is missing {exc}") from exc
    if cost != cfg["backtest"]["base_cost_bps"]:
        raise ValueError("The card cost must match the base cost used by random timing and per-regime results")

    regime = _read_sources(
        _REPO_ROOT / cfg["regimes"]["dir"],
        ("per_regime.parquet", "regime_share.parquet", "centroids.parquet"),
        splits,
        hashes,
        "regimes",
    )
    all_backtests = source["backtests"]
    card_backtests = all_backtests.loc[all_backtests["cost_bps"].eq(cost)]
    backtests = card_backtests.set_index(_STRATEGY_KEY)
    backtests_by_strategy = all_backtests.groupby(_STRATEGY_KEY, sort=False)
    timing = source["random_timing"].loc[lambda rows: rows["cost_bps"].eq(cost)].set_index(_STRATEGY_KEY)
    events = source["events"].loc[lambda rows: rows["h"].eq(24)].set_index(_STRATEGY_KEY, drop=False)
    baselines = source["baselines"].loc[lambda rows: rows["cost_bps"].eq(cost) & rows["baseline"].eq("buy_and_hold")]
    regime_rows = regime["per_regime"]
    if "cost_bps" not in regime_rows or not regime_rows["cost_bps"].eq(cost).fillna(False).all():
        raise ValueError("The per-regime table must record the configured card cost")
    selected_keys = [(pattern, symbol, params) for (pattern, symbol), params in selected.items()]
    regime_rows = regime_rows.loc[pd.MultiIndex.from_frame(regime_rows[_STRATEGY_KEY[:-1]]).isin(selected_keys)]
    cards = {}
    for split in splits:
        baseline = baselines.loc[baselines["split"].eq(split)].set_index("symbol").sort_index()
        for pattern, symbol, params in selected_keys:
            key = (pattern, symbol, params, split)
            if key not in backtests.index:
                raise ValueError(
                    f"Missing backtests row at card cost {cost} bps for {pattern} {symbol} ({params}) in {split!r}"
                )
            for name, table in (("random timing", timing), ("events", events)):
                if key not in table.index:
                    raise ValueError(f"Missing {name} row for {pattern} {symbol} ({params}) in split {split!r}")
            if symbol not in baseline.index:
                raise ValueError(f"Missing buy-and-hold row for {symbol} in split {split!r}")
        hours = baseline["n_hours"]
        for pattern, short in _PATTERNS.items():
            card_id = f"TL-RESULTS-{short}-{split.upper()}"
            lines = _header(card_id, split, hours, cfg)
            for symbol in sorted(cfg["data"]["symbols"]):
                params = selected.get((pattern, symbol))
                if params is None:
                    lines.extend(["", f"{symbol}: no validation selection."])
                    continue
                key = (pattern, symbol, params, split)
                lines.extend(
                    _pattern_lines(
                        symbol,
                        params,
                        backtests.loc[key],
                        baseline.loc[symbol],
                        timing.loc[key],
                        events.loc[key],
                        backtests_by_strategy.get_group(key),
                        cfg,
                    )
                )
            if pattern == "p1_sma_cross":
                grid = card_backtests.loc[card_backtests["pattern"].eq(pattern) & card_backtests["split"].eq(split)]
                lines.extend(["", f"Full parameter grid ({cost} bps per side):"])
                lines.extend(
                    f"{row.symbol} {row.params_id}: cumulative return {_percent(row.cum_return)}, "
                    f"Sharpe {_ratio(row.sharpe)}, max drawdown {_percent(row.max_drawdown)}"
                    for row in grid.sort_values(["symbol", "grid_index"]).itertuples(index=False)
                )
            cards[card_id] = lines

        card_id = f"TL-RESULTS-REGIMES-{split.upper()}"
        shares = regime["regime_share"]
        split_regimes = regime_rows.loc[regime_rows["split"].eq(split)]
        if split_regimes.empty or not shares["split"].eq(split).any():
            raise ValueError(f"Regime tables have no rows for split {split!r}; run the regimes step for it first")
        regime_hours = split_regimes.groupby("symbol")["attributed_hours"].first()
        cards[card_id] = _header(card_id, split, regime_hours, cfg, regimes=True) + _regime_lines(
            regime["centroids"],
            shares.loc[shares["split"].eq(split)],
            split_regimes,
        )

    output = _REPO_ROOT / cfg["cards"]["dir"]
    output.mkdir(parents=True, exist_ok=True)
    paths = {card_id: output / f"{card_id}.md" for card_id in cards}
    paths["index"] = output / "index.json"
    with TemporaryDirectory(dir=output) as temp_dir:
        staged = Path(temp_dir)
        for card_id, lines in cards.items():
            document = "\n".join([*lines, "", _NOTE, ""])
            hits = forbidden_phrases(document, cfg)
            if hits:
                raise ValueError(f"{card_id} contains forbidden wording: {hits}")
            (staged / paths[card_id].name).write_text(document, encoding="utf-8")
        results._write_json(
            staged / paths["index"].name,
            {
                "cards": list(cards),
                "provenance": {
                    "config_hash": config_hash(cfg),
                    "git_commit": git_commit(),
                    "source_sha256": hashes,
                },
            },
        )
        results._publish(staged, paths)
    return {"cards": list(cards), "dir": output}
