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
class CompareRequest:
    symbols: tuple[str, ...]
    start: str
    end: str
    label: str
    default_period: bool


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
_UNSUPPORTED_COMPARE_SYMBOL = re.compile(
    rf"\b(?:bch|bitcoin\s+cash|usdc|usd\s+coin|chainlink|matic|polygon|pol|cosmos|near\s+protocol"
    rf"|toncoin|pepe|sui|uniswap|apt|aptos|arb|arbitrum|xlm|stellar|ethereum\s+classic|xmr|monero"
    rf"|hbar|hedera|algo|algorand|aave|fil|filecoin|inj|injective|xtz|tezos|zec|zcash"
    rf"|(?-i:LINK|NEAR|DOT|TON|UNI|ATOM|ETC|OP)){_QUOTE_SUFFIX}\b",
    re.I,
)
_ALL_CAPS_TICKER = re.compile(r"\b[A-Z]{2,6}(?:[-/]?USDT?)?\b")
_ALLOWED_ALL_CAPS = frozenset(
    "BTC ETH XBT BTCUSDT ETHUSDT USD USDT SMA OK FY TL "
    "ALL AN AND ARE AS AT BE BEST BOTH BUY BY CAN CROSS DID DO DOES EACH FOR FROM HAD HAS HAVE HOLD HOW IN IS IT "
    "LAST OF ON OR OVER PAST RANK RETURN SHARPE SINCE THAN THAT THE THESE THIS THREE TO TREND TWO VS WAS "
    "WERE WHAT WHEN WHICH WHO WITH WORST ZSCORE".split()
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
_COMPARE_CUE = re.compile(
    r"\b(?:compare|comparison|rank|ranking|versus|vs|side[ -]+by[ -]+side|head[ -]+to[ -]+head)\b", re.I
)
_COMPARE_PRESENT_BEST = re.compile(r"\b(?:works?|performs?)\s+best\b", re.I)
_COMPARE_PAST = re.compile(r"\b(?:did|performed|fared|worked|returned|was|were|had|compared)\b", re.I)
_COMPARE_RELATIVE_PERIOD = re.compile(
    rf"{_RELATIVE_PERIOD.pattern}|\b(?:past|last|previous)\s+\d+\s+(?:hours?|days?|weeks?|months?|quarters?|years?)\b",
    re.I,
)
_COMPARE_PERIOD_WORD = re.compile(
    rf"\b(?:split|test|hours?|days?|weeks?|months?|years?|quarters?|periods?|past|last|recent|since|ago"
    rf"|(?:in|during|from|through|until)\s+(?:{'|'.join(_MONTH_NUMBERS)}))\b",
    re.I,
)
_PATTERN_ID = re.compile(r"\bP[123]\b", re.I)
_WHICH = re.compile(r"\bwhich\b", re.I)
_WHICH_SUBJECT = re.compile(r"\bwhich\s+(?:pattern|strategy)\b", re.I)
_GROUP_SUBJECT = re.compile(
    r"\b(?:(?:the|all|these|three|both|tradelens(?:'s)?)\s+(?:three\s+)?(?:patterns|strategies)|all\s+three)\b", re.I
)
_WHICH_PERFORMANCE = re.compile(
    r"\b(?:did|performed|worked|fared|was|were|had|returned|best|worst|better|highest|lowest)\b", re.I
)
_PERFORMANCE = re.compile(
    r"\b(?:did|do|perform\w*|return\w*|sharpe|backtest\w*|result\w*|drawdown|fared|best|worst|worked)\b", re.I
)
_FORECAST_ADVICE = re.compile(
    r"\b(?:will|would|should|shall|ought|going\s+(?:to|forward)|gonna|next|tomorrow|now|today|future|forecast|predict\w*"
    r"|expect\w*|recommend\w*|advice|advise|buy(?![-\s]+and[-\s]+hold\b)|sell|invest\w*|to\s+(?:use|trade)|upcoming"
    r"|i|me|my|mine|allocat\w*|portfolio|go\s+(?:long|short)|when\s+to)\b",
    re.I,
)


def _mentions_unsupported_compare_symbol(question: str) -> bool:
    if _UNSUPPORTED_SYMBOL.search(question) or _UNSUPPORTED_COMPARE_SYMBOL.search(question):
        return True
    return not question.isupper() and any(
        ticker not in _ALLOWED_ALL_CAPS and not any(regex.fullmatch(ticker) for regex in _SYMBOLS.values())
        for ticker in _ALL_CAPS_TICKER.findall(question)
    )


def is_compare_question(question: str) -> bool:
    """Recognize requests to compare historical performance across patterns."""
    if _FORECAST_ADVICE.search(question) or any(char.isalpha() and not char.isascii() for char in question):
        return False
    present_best = _COMPARE_PRESENT_BEST.search(question)
    which_cue = _WHICH.search(question) and (present_best or _WHICH_PERFORMANCE.search(question))
    if not (_COMPARE_CUE.search(question) or which_cue):
        return False
    if not (_GROUP_SUBJECT.search(question) or _WHICH_SUBJECT.search(question)):
        ids = {pattern_id.lower() for pattern_id in _PATTERN_ID.findall(question)}
        if (
            sum(pattern.split("_", 1)[0] in ids or bool(regex.search(question)) for pattern, regex in _PATTERNS.items())
            < 2
        ):
            return False
    if present_best or any(regex.search(question) for regex in (_DATE, _COMPARE_RELATIVE_PERIOD, _COMPARE_PERIOD_WORD)):
        return True
    return bool(
        _COMPARE_PAST.search(question)
        and (
            any(regex.search(question) for regex in (*_SYMBOLS.values(), _PERFORMANCE))
            or _mentions_unsupported_compare_symbol(question)
        )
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


def _period_refusal(start: str, end: str, cfg: dict, *, allow_frozen: bool) -> ToolRefusal | None:
    settings = cfg["tool"]
    if _overlaps_test(start, end, cfg) and not (allow_frozen and guard.is_frozen() and end <= settings["max_end"]):
        return ToolRefusal("sealed_period", REFUSALS["sealed_period"])
    if start < settings["min_start"] or end > settings["max_end"]:
        return ToolRefusal("out_of_range", REFUSALS["out_of_range"])
    return None


def _requested_symbols(question: str) -> tuple[str, ...]:
    return tuple(symbol for symbol, regex in _SYMBOLS.items() if regex.search(question)) or tuple(_SYMBOLS)


def parse_request(question: str, cfg: dict) -> ToolRequest | ToolRefusal | None:
    """Recognize a single pattern with an explicit historical period."""
    matches = [pattern for pattern, regex in _PATTERNS.items() if regex.search(question)]
    if matches and _RELATIVE_PERIOD.search(question):
        return ToolRefusal("relative_period", REFUSALS["relative_period"])
    if len(matches) != 1 or (period := _period(question)) is None:
        return None

    if _UNSUPPORTED_SYMBOL.search(question):
        return ToolRefusal("unsupported_symbol", REFUSALS["unsupported_symbol"])
    start, end, label = period
    if refusal := _period_refusal(start, end, cfg, allow_frozen=True):
        return refusal
    return ToolRequest(matches[0], _requested_symbols(question), start, end, label)


def parse_compare(question: str, cfg: dict) -> CompareRequest | ToolRefusal | None:
    """Parse a comparison, defaulting to the parameter selection split."""
    if not is_compare_question(question):
        return None
    if _COMPARE_RELATIVE_PERIOD.search(question):
        return ToolRefusal("relative_period", REFUSALS["relative_period"])
    if _mentions_unsupported_compare_symbol(question):
        return ToolRefusal("unsupported_symbol", REFUSALS["unsupported_symbol"])

    period = _period(question)
    if period is None:
        if re.search(r"\d", question):
            return ToolRefusal("out_of_range", REFUSALS["out_of_range"])
        if _COMPARE_PERIOD_WORD.search(question):
            return ToolRefusal("relative_period", REFUSALS["relative_period"])
        split = cfg["splits"][cfg["backtest"]["selection_split"]]
        start, end = str(split["start"]), str(split["end"])
        label = start[:4]
    else:
        start, end, label = period
    if refusal := _period_refusal(start, end, cfg, allow_frozen=False):
        return refusal
    return CompareRequest(_requested_symbols(question), start, end, label, period is None)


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


def run_compare(
    request: CompareRequest, klines: pd.DataFrame, cfg: dict, selection: dict
) -> dict[str, dict[str, dict]]:
    """Run each pattern over the same symbols and historical period."""
    for day in (request.start, request.end):
        if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
            raise ValueError(f"Expected a YYYY-MM-DD date, got {day!r}")
    if _overlaps_test(request.start, request.end, cfg):
        raise guard.SealedSplitError("Split 'test' is sealed for pattern comparisons.")
    return {
        pattern: run(
            ToolRequest(pattern, request.symbols, request.start, request.end, request.label), klines, cfg, selection
        )
        for pattern in _PATTERNS
    }


def _params_note(result: dict, cfg: dict) -> str:
    selection_split = cfg["backtest"]["selection_split"]
    dates = cfg["splits"][selection_split]
    if result["params_how"] == "selected":
        return f"selected on {selection_split} {dates['start']} to {dates['end']}, in-sample for this period"
    return f"fixed default, first grid point; the {selection_split} selection uses data after this period"


def card(request: ToolRequest, results: dict[str, dict], cfg: dict) -> tuple[str, str]:
    """Format the engine's results for the answer pipeline."""
    pattern = _PATTERN_LABELS[request.pattern]
    card_id = _card_id(request)
    cost = cfg["backtest"]["base_cost_bps"]
    lines = [
        f"[{card_id}] (TradeLens backtest, {request.label})",
        f"Request: {pattern} on {', '.join(request.symbols)}, {request.label}",
        f"Period: {request.start} to {request.end}",
        f"Costs: {cost} bps per side",
        "Baseline: buy-and-hold over the same hours",
        "Method: decided at the close of each hour and applied to the next bar; historical results, not a forecast.",
    ]
    for symbol in request.symbols:
        result = results[symbol]
        strategy, hold = result["strategy"], result["buy_and_hold"]
        params_note = _params_note(result, cfg)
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


def _compare_card_id(request: CompareRequest) -> str:
    return f"TL-TOOL-COMPARE-{request.start}-{request.end}"


def _compare_table_row(label: str, metrics: dict, params: str) -> str:
    return (
        f"| {label} | {_percent(metrics['cum_return'])} | {_ratio(metrics['sharpe'])} | "
        f"{_percent(metrics['max_drawdown'])} | {int(metrics['n_trades'])} | "
        f"{_percent(metrics['exposure'])} | {params} |"
    )


def compare_card(request: CompareRequest, results: dict[str, dict[str, dict]], cfg: dict) -> tuple[str, str]:
    card_id = _compare_card_id(request)
    cost = cfg["backtest"]["base_cost_bps"]
    lines = [
        f"[{card_id}] (TradeLens backtest, {request.label})",
        f"Request: compare the three patterns on {', '.join(request.symbols)}, {request.label}",
        f"Period: {request.start} to {request.end}",
        f"Costs: {cost} bps per side",
        "Baseline: buy-and-hold over the same hours",
        "Method: decided at the close of each hour and applied to the next bar; historical results, not a forecast.",
    ]
    for symbol in request.symbols:
        lines.extend(
            [
                "",
                symbol,
                "",
                "| Pattern | Cumulative return | Sharpe | Max drawdown | Trades | Exposure | Params |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for pattern, label in _PATTERN_LABELS.items():
            result = results[pattern][symbol]
            params = f"{result['params']} ({_params_note(result, cfg)})"
            lines.append(_compare_table_row(label, result["strategy"], params))
        hold = results[next(iter(_PATTERNS))][symbol]["buy_and_hold"]
        lines.append(_compare_table_row("Buy-and-hold", hold, "—"))
    return card_id, "\n".join(lines)


def _compare_figures(metrics: dict) -> str:
    trades = int(metrics["n_trades"])
    trade_label = "trade" if trades == 1 else "trades"
    return (
        f"cumulative return {_percent(metrics['cum_return'])}, Sharpe {_ratio(metrics['sharpe'])}, "
        f"max drawdown {_percent(metrics['max_drawdown'])}, {trades} {trade_label}"
    )


def compare_summary(request: CompareRequest, results: dict[str, dict[str, dict]], cfg: dict) -> str:
    citation = f"[{_compare_card_id(request)}]"
    cost = cfg["backtest"]["base_cost_bps"]
    lines = []
    if request.default_period:
        split = cfg["backtest"]["selection_split"]
        lines.append(
            f"No period was named, so this uses the {split} year {request.start} to {request.end}, "
            "where the parameters were selected. These results are in-sample."
        )
    elif any(results[p][s]["params_how"] == "selected" for p in results for s in request.symbols):
        split = cfg["backtest"]["selection_split"]
        lines.append(f"The parameters were selected on the {split} year, so these results are in-sample.")
    for symbol in request.symbols:
        lines.append(f"{symbol}, {request.start} to {request.end}, costs {cost} bps per side, after costs:")
        sharpes = {}
        for pattern, label in _PATTERN_LABELS.items():
            strategy = results[pattern][symbol]["strategy"]
            lines.append(f"{symbol} {label}: {_compare_figures(strategy)} {citation}")
            if math.isfinite(strategy["sharpe"]):
                sharpes[label] = strategy["sharpe"]

        hold = results[next(iter(_PATTERNS))][symbol]["buy_and_hold"]
        lines.append(f"Buy-and-hold: {_compare_figures(hold)} {citation}")
        if sharpes:
            top_sharpe = max(sharpes.values())
            top_labels = " and ".join(label for label, sharpe in sharpes.items() if sharpe == top_sharpe)
            lines.append(
                f"Highest Sharpe after costs on {symbol} in this period, among the three patterns: "
                f"{top_labels} (Sharpe {_ratio(top_sharpe)}); "
                f"buy-and-hold had Sharpe {_ratio(hold['sharpe'])} {citation}."
            )
        else:
            lines.append(f"No pattern had a defined Sharpe on {symbol} in this period {citation}.")
    lines.append(f"Historical, after costs; not a forecast. {citation}")
    return "\n".join(lines)


def compare_method_text() -> str:
    return " ".join((*_PATTERN_METHOD.values(), _TIMING_METHOD, "[TL-METHOD]"))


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
            comparison = parse_compare(question, cfg)
            request = parse_request(question, cfg) if comparison is None else comparison
        except Exception:
            return None
        if not isinstance(request, (ToolRequest, CompareRequest)):
            return request
        try:
            if isinstance(request, CompareRequest):
                compared = run_compare(request, klines, cfg, selection)
            else:
                results = run(request, klines, cfg, selection)
        except Exception as exc:
            ask.log_exception("tool", exc)
            return ToolRefusal("unavailable", REFUSALS["unavailable"])
        if isinstance(request, CompareRequest):
            return ToolCard(
                *compare_card(request, compared, cfg), compare_summary(request, compared, cfg), compare_method_text()
            )
        return ToolCard(*card(request, results, cfg), summary(request, results, cfg), method_text(request))

    return run_tool
