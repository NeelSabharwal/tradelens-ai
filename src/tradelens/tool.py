"""Parse historical backtest requests and format engine results with method notes."""

import json
import math
import re
from calendar import monthrange
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import NamedTuple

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


class ToolCard(NamedTuple):
    card_id: str
    text: str
    summary: str
    method: str = ""


REFUSALS: dict[str, str] = {
    "unsupported_symbol": "The backtest tool covers BTC and ETH only.",
    "sealed_period": (
        "Backtests on 2025 aren't available yet: that year is held out for the project's final evaluation."
    ),
    "out_of_range": "That period is outside the dates the backtest tool covers (the training and validation years).",
    "relative_period": (
        "The backtest tool needs a named period from 2021 to 2024: a year, quarter or month, for example "
        '"How did trend following do on BTC in 2023?". Relative periods such as "this year" or '
        '"last month" aren\'t supported.'
    ),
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
_PATTERN_METHOD = {
    "p1_sma_cross": (
        "P1 compares a fast and a slow simple moving average of hourly closes. "
        "The position is long when the fast average is above the slow average and flat otherwise."
    ),
    "p2_zscore": (
        "P2 measures how far the close is from its n-hour average, in units of the n-hour standard deviation "
        "(a z-score). It enters long when the z-score falls below minus k, and exits when the z-score returns to "
        "zero or above, or after 48 hours (a time stop)."
    ),
    "p3_donchian": (
        "P3 enters long when the close rises above the highest high of the previous n hours. "
        "The current bar is excluded from the channel. "
        "It exits when the close falls below the lowest low of the previous n/2 hours."
    ),
}
_TIMING_METHOD = (
    "A signal at hour t uses only bars that closed at or before t. "
    "The position decided at the close of hour t is held during the next hour, t+1. "
    "The strategy return in hour t+1 is the position times the simple price return of that hour, "
    "minus the cost per side times the change in position."
)
_QUOTE_SUFFIX = r"(?:[-/]?usdt?|[-/]?usd)?"
_SYMBOLS = {
    "BTCUSDT": re.compile(rf"\b(?:btc|bitcoin|xbt){_QUOTE_SUFFIX}\b", re.I),
    "ETHUSDT": re.compile(rf"\b(?:eth|ether|ethereum){_QUOTE_SUFFIX}\b", re.I),
}
_UNSUPPORTED_SYMBOL = re.compile(
    rf"\b(?:sol|solana|doge|dogecoin|xrp|ripple|ada|cardano|bnb|ltc|litecoin|polkadot|avax|avalanche|shib|tron|trx)"
    rf"{_QUOTE_SUFFIX}\b",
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
_ISO_MONTH_DAY = r"-[0-9]{2}-[0-9]{2}"
_RELATIVE_PERIOD = re.compile(
    r"\b(?:(?:this|last|past|previous)\s+(?:year|month|week|quarter)"
    r"|today|yesterday|recently|lately|currently|right\s+now"
    r"|year(?:\s+to\s+|-to-)date|ytd"
    r"|(?:past|last)\s+\d+\s+(?:days|weeks|months|years))\b",
    re.I | re.ASCII,
)
_DATE = re.compile(
    rf"\b(?:(?P<iso>[0-9]{{4}}{_ISO_MONTH_DAY})"
    rf"|Q(?P<quarter>[1-4])\s+(?P<quarter_year>{_YEAR})(?!{_ISO_MONTH_DAY}\b)"
    rf"|(?P<month>{'|'.join(_MONTH_NUMBERS)})\s+(?P<month_year>{_YEAR})(?!{_ISO_MONTH_DAY}\b)"
    rf"|(?P<year>{_YEAR}))\b",
    re.I | re.ASCII,
)


def _period(question: str) -> tuple[str, str, str] | None:
    periods = []
    for match in _DATE.finditer(question):
        if iso := match["iso"]:
            try:
                start = end = date.fromisoformat(iso)
            except ValueError:
                return None
            label = iso
        elif match["quarter"]:
            quarter, year = int(match["quarter"]), int(match["quarter_year"])
            last_month = quarter * 3
            start = date(year, last_month - 2, 1)
            end = date(year, last_month, monthrange(year, last_month)[1])
            label = f"Q{quarter} {year}"
        elif match["month"]:
            month = _MONTH_NUMBERS.get(match["month"].lower())
            if month is None:
                continue
            year = int(match["month_year"])
            start = date(year, month, 1)
            end = date(year, month, monthrange(year, month)[1])
            label = f"{_MONTHS[month - 1]} {year}"
        else:
            year = int(match["year"])
            start, end = date(year, 1, 1), date(year, 12, 31)
            label = match["year"]
        periods.append((start.isoformat(), end.isoformat(), label))

    if not periods:
        return None
    if len(periods) == 1:
        return periods[0]
    first = min(start for start, _, _ in periods)
    last = max(end for _, end, _ in periods)
    return first, last, f"{first} to {last}"


def _overlaps_test(start: str, end: str, cfg: dict) -> bool:
    split = cfg["splits"]["test"]
    return start <= str(split["end"]) and end >= str(split["start"])


def parse_request(question: str, cfg: dict) -> ToolRequest | ToolRefusal | None:
    """Recognize a single pattern with an explicit historical period."""
    matches = [pattern for pattern, regex in _PATTERNS.items() if regex.search(question)]
    if matches and _RELATIVE_PERIOD.search(question):
        return ToolRefusal("relative_period", REFUSALS["relative_period"])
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


def params_for(request: ToolRequest, symbol: str, cfg: dict, selection: dict) -> tuple[str, str]:
    """Use selected parameters only once the selection split is complete."""
    selection_split = cfg["backtest"]["selection_split"]
    if request.end >= str(cfg["splits"][selection_split]["end"]):
        selected = {(row["pattern"], row["symbol"]): row["params_id"] for row in selection["selected"]}
        return selected[request.pattern, symbol], "selected"
    params = next(params for pattern, params in patterns.grid(cfg) if pattern == request.pattern)
    return patterns.params_id(params), "default"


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
    test_start = _start_ms(cfg["splits"]["test"]["start"])
    times = klines["open_time"]
    cost = cfg["backtest"]["base_cost_bps"]
    results = {}
    for symbol in request.symbols:
        bars = klines.loc[klines["symbol"].eq(symbol) & times.le(end)].sort_values("open_time", ignore_index=True)
        if bars["split"].eq("test").any() or bars["open_time"].ge(test_start).any():
            guard.require_frozen("Split 'test'")
        period = bars["open_time"].ge(start)
        period_times = bars.loc[period, "open_time"]
        if period_times.empty or period_times.iloc[0] != start or period_times.iloc[-1] != end:
            raise ValueError(f"Bars do not cover the full requested period for {symbol}")
        backtest.validate_bars(bars)

        params_id, how = params_for(request, symbol, cfg, selection)
        signal = patterns.signal(bars, request.pattern, _parse_params(params_id), cfg)
        weights = backtest.positions(signal).loc[period]
        returns = backtest.bar_returns(bars["close"]).loc[period]
        hold_weights = pd.Series(1.0, index=returns.index)
        results[symbol] = {
            "params": params_id,
            "params_how": how,
            "n_hours": len(returns),
            "strategy": _stable_metrics(backtest.evaluate_split_positions(weights, returns, cost, cfg)),
            "buy_and_hold": _stable_metrics(backtest.evaluate_split_positions(hold_weights, returns, cost, cfg)),
        }
    return results


def _card_id(request: ToolRequest) -> str:
    pattern_id = _PATTERN_LABELS[request.pattern].split()[0]
    return f"TL-TOOL-{pattern_id}-{request.start}-{request.end}"


def card(request: ToolRequest, results: dict[str, dict], cfg: dict) -> tuple[str, str]:
    """Format the engine's results for the answer pipeline."""
    pattern = _PATTERN_LABELS[request.pattern]
    card_id = _card_id(request)
    cost = cfg["backtest"]["base_cost_bps"]
    selection_split = cfg["backtest"]["selection_split"]
    selection_dates = cfg["splits"][selection_split]
    lines = [
        f"[{card_id}] (TradeLens backtest, {request.label})",
        f"Request: {pattern} on {', '.join(request.symbols)}, {request.label}",
        f"Period: {request.start} to {request.end}",
        f"Costs: {cost} bps per side",
        "Baseline: buy-and-hold over the same hours",
        "Method: decided at the close of each hour and applied to the next bar; "
        "historical results, not a forecast.",
    ]
    for symbol in request.symbols:
        result = results[symbol]
        strategy, hold = result["strategy"], result["buy_and_hold"]
        if result["params_how"] == "selected":
            params_note = (
                f"selected on {selection_split} {selection_dates['start']} to {selection_dates['end']}, "
                "in-sample for this period"
            )
        else:
            params_note = (
                f"fixed default, first grid point; the {selection_split} selection uses data after this period"
            )
        lines.extend(
            [
                "",
                symbol,
                f"Params ({params_note}): {result['params']}",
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


def summary(request: ToolRequest, results: dict[str, dict], cfg: dict) -> str:
    """Write the historical results alongside their buy-and-hold baseline."""
    pattern = _PATTERN_LABELS[request.pattern]
    card_id = _card_id(request)
    cost = cfg["backtest"]["base_cost_bps"]
    lines = []
    for symbol in request.symbols:
        result = results[symbol]
        strategy, hold = result["strategy"], result["buy_and_hold"]
        trades = strategy["n_trades"]
        trade_label = "trade" if trades == 1 else "trades"
        lines.append(
            f"{symbol}, {request.start} to {request.end}, costs {cost} bps per side: "
            f"the {pattern} pattern had a cumulative return of {_percent(strategy['cum_return'])}, "
            f"Sharpe {_ratio(strategy['sharpe'])}, max drawdown {_percent(strategy['max_drawdown'])} "
            f"and {trades} {trade_label} [{card_id}]. "
            f"Buy-and-hold over the same hours had a cumulative return of {_percent(hold['cum_return'])}, "
            f"Sharpe {_ratio(hold['sharpe'])} and max drawdown {_percent(hold['max_drawdown'])} [{card_id}]."
        )
    lines.append(f"These are historical results, not a forecast [{card_id}].")
    return "\n".join(lines)


def method_text(request: ToolRequest) -> str:
    """Quote the pattern and timing sentences from TL-METHOD."""
    return f"{_PATTERN_METHOD[request.pattern]} {_TIMING_METHOD} [TL-METHOD]"


def _load_selection(cfg: dict) -> dict:
    path = _REPO_ROOT / cfg["results"]["dir"] / "selection.json"
    return json.loads(path.read_text(encoding="utf-8"))


def make_tool(cfg: dict) -> Callable[[str], ToolRefusal | ToolCard | None] | None:
    """Load prepared inputs once for the lifetime of the tool callable."""
    settings = cfg.get("tool", {})
    if not settings.get("enabled"):
        return None
    path = _REPO_ROOT / settings["data_path"]
    if not path.is_file():
        return None

    from tradelens import ask

    try:
        klines = pd.read_parquet(path)
        selection = _load_selection(cfg)
    except Exception as exc:
        ask.log_exception("tool inputs", exc)
        return None

    def run_tool(question: str) -> ToolRefusal | ToolCard | None:
        try:
            request = parse_request(question, cfg)
        except Exception:
            return None
        if not isinstance(request, ToolRequest):
            return request
        try:
            results = run(request, klines, cfg, selection)
        except Exception as exc:
            ask.log_exception("tool", exc)
            return ToolRefusal("unavailable", REFUSALS["unavailable"])
        return ToolCard(*card(request, results, cfg), summary(request, results, cfg), method_text(request))

    return run_tool
