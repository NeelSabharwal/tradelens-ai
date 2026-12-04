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


def _header(card_id: str, split: str, hours: pd.Series, cfg: dict) -> list[str]:
    start, end = (str(cfg["splits"][split][key]) for key in ("start", "end"))
    counts = hours.unique()
    if len(counts) == 1:
        hours_text = str(int(counts[0]))
    else:
        hours_text = ", ".join(f"{symbol} {int(count)}" for symbol, count in hours.items()) or "unavailable"
    return [
        f"[{card_id}] (TradeLens results, {split} {start[:4]})",
        f"Split: {split}",
        f"Period: {start} to {end}",
        f"Costs: {cfg['cards']['cost_bps']} bps per side",
        "Baseline: buy-and-hold and random timing (same trades and exposure)",
        f"Hours: {hours_text}",
    ]


def _pattern_lines(
    symbol: str, params: str, backtest: pd.Series, baseline: pd.Series, timing: pd.Series, event: pd.Series, cfg: dict
) -> list[str]:
    if event["too_few"]:
        event_text = f"too few events (n < {int(cfg['event_study']['min_events'])})"
    else:
        event_text = f"mean forward log return {_percent(event['mean'])} (n = {int(event['n'])})"
    return [
        "",
        f"{symbol}",
        f"Params: {params}",
        f"Cumulative return: {_percent(backtest['cum_return'])}",
        f"Sharpe: {_ratio(backtest['sharpe'])}",
        f"Max drawdown: {_percent(backtest['max_drawdown'])}",
        f"Trades: {int(backtest['n_trades'])}",
        f"Exposure: {_percent(backtest['exposure'])}",
        f"Buy-and-hold: cumulative return {_percent(baseline['cum_return'])}, Sharpe {_ratio(baseline['sharpe'])}",
        f"Random timing Sharpe percentile: {_ratio(timing['sharpe_percentile'])}",
        f"Event study ({int(event['h'])} h): {event_text}",
    ]


def _regime_lines(centroids: pd.DataFrame, shares: pd.DataFrame, rows: pd.DataFrame, cfg: dict) -> list[str]:
    # The centroids' k column stores zero-based labels, one row per fitted regime.
    lines = ["", f"K: {len(centroids)}"]
    share_by_regime = shares.set_index("regime")["share"]
    for centroid in centroids.sort_values("k").itertuples(index=False):
        lines.append(f"{centroid.name}: share {_percent(share_by_regime.get(centroid.k, math.nan))}")
    ci_level = f"{cfg['regimes']['ci']['level'] * 100:g} %"
    lines.append("")
    for row in rows.sort_values(["pattern", "symbol", "regime"]).itertuples(index=False):
        lines.append(
            f"{_PATTERNS[row.pattern]} {row.symbol}, {row.name}: "
            f"mean hourly return {_bps(row.mean_return)}, Sharpe {_ratio(row.sharpe)}, hours {int(row.hours)}, "
            f"{ci_level} CI [{_bps(row.ci_low)}, {_bps(row.ci_high)}]"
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
    if selection["selection_split"] != "val" or selection["cost_bps"] != cost:
        raise ValueError("selection.json must contain validation selections at the configured card cost")
    if cost != cfg["backtest"]["base_cost_bps"]:
        raise ValueError("The card cost must match the base cost used by random timing and per-regime results")

    regime = _read_sources(
        _REPO_ROOT / cfg["regimes"]["dir"],
        ("per_regime.parquet", "regime_share.parquet", "centroids.parquet"),
        splits,
        hashes,
        "regimes",
    )
    selected = {(row["pattern"], row["symbol"]): row["params_id"] for row in selection["selected"]}
    backtests = source["backtests"].loc[lambda rows: rows["cost_bps"].eq(cost)].set_index(_STRATEGY_KEY)
    timing = source["random_timing"].loc[lambda rows: rows["cost_bps"].eq(cost)].set_index(_STRATEGY_KEY)
    events = source["events"].loc[lambda rows: rows["h"].eq(24)].set_index(_STRATEGY_KEY, drop=False)
    baselines = source["baselines"].loc[lambda rows: rows["cost_bps"].eq(cost) & rows["baseline"].eq("buy_and_hold")]
    regime_rows = regime["per_regime"]
    selected_keys = [(pattern, symbol, params) for (pattern, symbol), params in selected.items()]
    regime_rows = regime_rows.loc[pd.MultiIndex.from_frame(regime_rows[_STRATEGY_KEY[:-1]]).isin(selected_keys)]
    cards = {}
    for split in splits:
        baseline = baselines.loc[baselines["split"].eq(split)].set_index("symbol").sort_index()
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
                        symbol, params, backtests.loc[key], baseline.loc[symbol], timing.loc[key], events.loc[key], cfg
                    )
                )
            cards[card_id] = lines

        card_id = f"TL-RESULTS-REGIMES-{split.upper()}"
        shares = regime["regime_share"]
        cards[card_id] = _header(card_id, split, hours, cfg) + _regime_lines(
            regime["centroids"],
            shares.loc[shares["split"].eq(split)],
            regime_rows.loc[regime_rows["split"].eq(split)],
            cfg,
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
