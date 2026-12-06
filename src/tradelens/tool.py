"""Parse historical backtest requests and build evidence cards from the quant engine."""

import json
import math
import re
from calendar import monthrange
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import pandas as pd

from tradelens import backtest, guard, patterns
from tradelens.cards import _percent, _ratio
from tradelens.config import _REPO_ROOT
from tradelens.data import HOUR_MS


@dataclass(frozen=True)
class ToolRequest:
    pattern: str
    symbols: tuple[str, ...]
    start: str
    end: str
    label: str


@dataclass(frozen=True)
class ToolRefusal:
    reason: str
    message: str


REFUSALS: dict[str, str] = {
    "unsupported_symbol": "The backtest tool covers BTC and ETH only.",
    "sealed_period": (
        "Backtests on 2025 aren't available yet: that year is held out for the project's final evaluation."
    ),
    "out_of_range": "That period is outside the dates the backtest tool covers (the training and validation years).",
    "unavailable": "The backtest tool is unavailable right now. Please try again.",
}

_PATTERNS = {
    "p1_sma_cross": re.compile(r"\b(?:trend(?:[ -]following)?|moving[ -]average|sma|crossover|momentum)\b", re.I),
    "p2_zscore": re.compile(r"\b(?:mean[ -]reversion|z-?score)\b", re.I),
    "p3_donchian": re.compile(r"\b(?:break-?out|donchian|channel)\b", re.I),
}
_PATTERN_LABELS = {
    "p1_sma_cross": "P1 trend (SMA cross)",
    "p2_zscore": "P2 mean reversion (z-score)",
    "p3_donchian": "P3 breakout (Donchian)",
}
_SYMBOLS = {
    "BTCUSDT": re.compile(r"\b(?:btc|bitcoin|xbt)\b", re.I),
    "ETHUSDT": re.compile(r"\b(?:eth|ether|ethereum)\b", re.I),
}
_UNSUPPORTED_SYMBOL = re.compile(
    r"\b(?:sol|solana|doge|dogecoin|xrp|ripple|ada|cardano|bnb|ltc|litecoin|polkadot|avax|avalanche|shib|tron|trx)\b",
    re.I,
)
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_MONTH_NUMBERS = {name.lower(): number for number, month in enumerate(_MONTHS, 1) for name in (month, month[:3])}
_YEAR = r"(?:19|20)[0-9]{2}"
_ISO_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_ISO_RANGE = re.compile(rf"\b({_ISO_DATE})(?:\s+(?:to|and|until|through)\s+|\s*[-–]\s*)({_ISO_DATE})\b", re.I)
_QUARTER = re.compile(rf"\bQ([1-4])\s+({_YEAR})\b", re.I)
_MONTH = re.compile(rf"\b({'|'.join(_MONTH_NUMBERS)})\s+({_YEAR})\b", re.I)
_YEARS = re.compile(rf"\b{_YEAR}\b")


def _period(question: str) -> tuple[str, str, str] | None:
    if match := _ISO_RANGE.search(question):
        start, end = match.groups()
        try:
            first, last = date.fromisoformat(start), date.fromisoformat(end)
        except ValueError:
            return None
        if first <= last:
            return start, end, f"{start} to {end}"
        return None

    if match := _QUARTER.search(question):
        quarter, year = map(int, match.groups())
        last_month = quarter * 3
        start = date(year, last_month - 2, 1)
        end = date(year, last_month, monthrange(year, last_month)[1])
        return start.isoformat(), end.isoformat(), f"Q{quarter} {year}"

    if match := _MONTH.search(question):
        month = _MONTH_NUMBERS[match[1].lower()]
        year = int(match[2])
        start = date(year, month, 1)
        end = date(year, month, monthrange(year, month)[1])
        return start.isoformat(), end.isoformat(), f"{_MONTHS[month - 1]} {year}"

    years = _YEARS.findall(question)
    if years:
        first, last = min(years), max(years)
        return f"{first}-01-01", f"{last}-12-31", first if first == last else f"{first} to {last}"
    return None


def _overlaps_test(start: str, end: str, cfg: dict) -> bool:
    split = cfg["splits"]["test"]
    return start <= str(split["end"]) and end >= str(split["start"])


def parse_request(question: str, cfg: dict) -> ToolRequest | ToolRefusal | None:
    """Recognize a single pattern with an explicit historical period."""
    matches = [pattern for pattern, regex in _PATTERNS.items() if regex.search(question)]
    if len(matches) != 1 or (period := _period(question)) is None:
        return None

    if _UNSUPPORTED_SYMBOL.search(question):
        return ToolRefusal("unsupported_symbol", REFUSALS["unsupported_symbol"])
    symbols = tuple(symbol for symbol, regex in _SYMBOLS.items() if regex.search(question)) or tuple(_SYMBOLS)

    start, end, label = period
    settings = cfg["tool"]
    if _overlaps_test(start, end, cfg) and not (guard.is_frozen() and end <= settings["max_end"]):
        return ToolRefusal("sealed_period", REFUSALS["sealed_period"])
    if start < settings["min_start"] or end > settings["max_end"]:
        return ToolRefusal("out_of_range", REFUSALS["out_of_range"])
    return ToolRequest(matches[0], symbols, start, end, label)


def _start_ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").as_unit("ms").asm8.astype("int64"))


def _end_ms(day: str) -> int:
    return _start_ms(day) + 23 * HOUR_MS


def _parse_params(params_id: str) -> dict[str, int | float]:
    params = {}
    for pair in params_id.split(","):
        key, value = pair.split("=")
        try:
            params[key] = int(value)
        except ValueError:
            params[key] = float(value)
    return params


def _stable_metrics(result: backtest.BacktestResult) -> dict[str, int | float]:
    # Reuse the same NaN object for undefined metrics so repeated result dictionaries compare equal.
    return {key: math.nan if math.isnan(value) else value for key, value in result.metrics.items()}


def run(request: ToolRequest, klines: pd.DataFrame, cfg: dict, selection: dict) -> dict[str, dict]:
    """Evaluate the requested hours using the available history through the final bar."""
    if _overlaps_test(request.start, request.end, cfg):
        guard.require_frozen("Split 'test'")

    start, end = _start_ms(request.start), _end_ms(request.end)
    times = klines["open_time"]
    requested_symbols = klines["symbol"].isin(request.symbols)
    if klines.loc[requested_symbols & times.between(start, end), "split"].eq("test").any():
        guard.require_frozen("Split 'test'")

    selected = {(row["pattern"], row["symbol"]): row["params_id"] for row in selection["selected"]}
    cost = cfg["backtest"]["base_cost_bps"]
    results = {}
    for symbol in request.symbols:
        bars = klines.loc[klines["symbol"].eq(symbol) & times.le(end)].sort_values("open_time", ignore_index=True)
        period = bars["open_time"].ge(start)
        if not period.any():
            raise ValueError(f"No bars in the requested period for {symbol}")
        backtest.validate_bars(bars)

        params_id = selected[request.pattern, symbol]
        signal = patterns.signal(bars, request.pattern, _parse_params(params_id), cfg)
        weights = backtest.positions(signal).loc[period]
        returns = backtest.bar_returns(bars["close"]).loc[period]
        hold_weights = pd.Series(1.0, index=returns.index)
        results[symbol] = {
            "params": params_id,
            "n_hours": len(returns),
            "strategy": _stable_metrics(backtest.evaluate_split_positions(weights, returns, cost, cfg)),
            "buy_and_hold": _stable_metrics(backtest.evaluate_split_positions(hold_weights, returns, cost, cfg)),
        }
    return results


def card(request: ToolRequest, results: dict[str, dict], cfg: dict) -> tuple[str, str]:
    """Format the engine's results for the answer pipeline."""
    pattern = _PATTERN_LABELS[request.pattern]
    pattern_id = pattern.split()[0]
    card_id = f"TL-TOOL-{pattern_id}-{request.start}-{request.end}"
    cost = cfg["backtest"]["base_cost_bps"]
    selection_split = cfg["backtest"]["selection_split"]
    lines = [
        f"[{card_id}] (TradeLens backtest, {request.label})",
        f"Request: {pattern} on {', '.join(request.symbols)}, {request.label}",
        f"Period: {request.start} to {request.end}",
        f"Costs: {cost} bps per side",
        "Baseline: buy-and-hold over the same hours",
        "Method: decided at the close of each hour and applied to the next bar; "
        f"parameters selected on {selection_split}; historical results, not a forecast.",
    ]
    for symbol in request.symbols:
        result = results[symbol]
        strategy, hold = result["strategy"], result["buy_and_hold"]
        lines.extend(
            [
                "",
                symbol,
                f"Params (selected on val): {result['params']}",
                f"Hours: {result['n_hours']}",
                f"Cumulative return: {_percent(strategy['cum_return'])}",
                f"Sharpe: {_ratio(strategy['sharpe'])}",
                f"Max drawdown: {_percent(strategy['max_drawdown'])}",
                f"Trades: {strategy['n_trades']}",
                f"Exposure: {_percent(strategy['exposure'])}",
                f"Buy-and-hold: cumulative return {_percent(hold['cum_return'])}, "
                f"Sharpe {_ratio(hold['sharpe'])}, max drawdown {_percent(hold['max_drawdown'])}",
            ]
        )
    return card_id, "\n".join(lines)


def _load_selection(cfg: dict) -> dict:
    path = _REPO_ROOT / cfg["results"]["dir"] / "selection.json"
    return json.loads(path.read_text(encoding="utf-8"))


def make_tool(cfg: dict) -> Callable[[str], ToolRefusal | tuple[str, str] | None] | None:
    """Load prepared inputs once for the lifetime of the tool callable."""
    settings = cfg.get("tool", {})
    if not settings.get("enabled"):
        return None
    path = _REPO_ROOT / settings["data_path"]
    if not path.is_file():
        return None

    from tradelens import ask

    klines = pd.read_parquet(path)
    selection = _load_selection(cfg)

    def run_tool(question: str) -> ToolRefusal | tuple[str, str] | None:
        request = parse_request(question, cfg)
        if not isinstance(request, ToolRequest):
            return request
        try:
            results = run(request, klines, cfg, selection)
        except Exception as exc:
            ask.log_exception("tool", exc)
            return ToolRefusal("unavailable", REFUSALS["unavailable"])
        return card(request, results, cfg)

    return run_tool
