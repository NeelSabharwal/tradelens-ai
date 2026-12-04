"""Check hourly klines and render a deterministic quality report."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tradelens.config import config_hash, git_commit
from tradelens.data import HOUR_MS, month_range

_LABELS = {
    "rows": "Rows (raw)",
    "duplicates": "Duplicates",
    "missing_hours": "Missing hours",
    "gaps": "Gaps longer than one hour",
    "outliers": "Absolute log-return outliers",
    "first_timestamp": "First timestamp",
    "last_timestamp": "Last timestamp",
    "hour_aligned": "Hour alignment",
    "ohlc": "OHLC bounds",
    "volume_nonneg": "Nonnegative volume",
    "taker_le_volume": "Taker-buy base volume within total volume",
    "cross_asset_alignment": "Cross-asset alignment",
    "checksum": "Verified archives",
}


@dataclass
class CheckResult:
    """A check outcome and its impact on the build."""

    name: str
    symbol: str
    passed: bool
    value: int | bool | None
    details: list[str]
    failing: bool


def _format_timestamp(value: int) -> str:
    return pd.to_datetime(value, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")


def _gap_details(missing_times: np.ndarray) -> list[str]:
    breaks = np.flatnonzero(np.diff(missing_times) != HOUR_MS) + 1
    return [
        f"{_format_timestamp(run[0])} to {_format_timestamp(run[-1])} ({len(run)} hours)"
        for run in np.split(missing_times, breaks)
        if len(run) > 1
    ]


def _outlier_details(hourly: pd.DataFrame, threshold: float) -> list[str]:
    closes = hourly["close"].where(~hourly["missing"] & (hourly["close"] > 0))
    returns = np.log(closes).diff().where(hourly["open_time"].diff().eq(HOUR_MS))
    outliers = returns.abs() > threshold
    return [
        f"{_format_timestamp(timestamp)} (log-return {value:+.6f})"
        for timestamp, value in zip(hourly.loc[outliers, "open_time"], returns[outliers], strict=True)
    ]


def _violation_check(name: str, symbol: str, times: pd.Series) -> CheckResult:
    details = [_format_timestamp(time) for time in times]
    return CheckResult(name, symbol, not details, len(details), details, True)


def _symbol_checks(symbol: str, raw: pd.DataFrame, hourly: pd.DataFrame, outlier_threshold: float) -> list[CheckResult]:
    missing = hourly["missing"]
    observed = hourly.loc[~missing]
    observed_times = observed["open_time"]
    gaps = _gap_details(hourly.loc[missing, "open_time"].to_numpy())
    outliers = _outlier_details(hourly, outlier_threshold)
    aligned = raw["open_time"].mod(HOUR_MS).eq(0)
    ohlc_valid = (
        observed["low"].le(observed["open"])
        & observed["low"].le(observed["close"])
        & observed["high"].ge(observed["open"])
        & observed["high"].ge(observed["close"])
    )
    volume_valid = observed["volume"].ge(0)
    taker_valid = observed["taker_buy_base"].le(observed["volume"])

    return [
        CheckResult("rows", symbol, True, len(raw), [], False),
        CheckResult("duplicates", symbol, True, int(raw["open_time"].duplicated().sum()), [], False),
        CheckResult("missing_hours", symbol, True, int(missing.sum()), [], False),
        CheckResult("gaps", symbol, True, len(gaps), gaps, False),
        CheckResult("outliers", symbol, True, len(outliers), outliers, False),
        CheckResult("first_timestamp", symbol, True, None if observed.empty else int(observed_times.iat[0]), [], False),
        CheckResult("last_timestamp", symbol, True, None if observed.empty else int(observed_times.iat[-1]), [], False),
        _violation_check("hour_aligned", symbol, raw.loc[~aligned, "open_time"].sort_values()),
        _violation_check("ohlc", symbol, observed_times[~ohlc_valid]),
        _violation_check("volume_nonneg", symbol, observed_times[~volume_valid]),
        _violation_check("taker_le_volume", symbol, observed_times[~taker_valid]),
    ]


def run_quality_checks(
    raw_frames: dict[str, pd.DataFrame],
    processed: pd.DataFrame,
    cfg: dict,
    checksums_verified: int | None = None,
) -> list[CheckResult]:
    """Check raw bars, the processed grid, and the archive verification count."""
    data_cfg = cfg["data"]
    symbols = sorted(data_cfg["symbols"])
    threshold = cfg["quality"]["outlier_abs_log_return"]
    results = []
    indexes = {}
    for symbol in symbols:
        hourly = processed.loc[processed["symbol"].eq(symbol)].sort_values("open_time")
        indexes[symbol] = hourly["open_time"].to_numpy()
        results.extend(_symbol_checks(symbol, raw_frames[symbol], hourly, threshold))

    reference = next(iter(indexes.values()), np.array([], dtype="int64"))
    misaligned = [symbol for symbol, times in indexes.items() if not times.size or not np.array_equal(times, reference)]
    aligned = not misaligned
    results.append(
        CheckResult(
            "cross_asset_alignment",
            "ALL",
            aligned,
            aligned,
            [f"{symbol} has a missing or mismatched hourly index." for symbol in misaligned],
            True,
        )
    )
    if checksums_verified is not None:
        expected = len(symbols) * len(month_range(data_cfg["start_month"], data_cfg["end_month"]))
        verified = checksums_verified == expected
        details = [] if verified else [f"Expected {expected} verified archives."]
        results.append(CheckResult("checksum", "ALL", verified, checksums_verified, details, True))
    return results


def _exception_reasons(exceptions: list[dict]) -> dict[tuple[str, str], str]:
    return {(entry["check"], entry["symbol"]): entry.get("reason", "") for entry in exceptions}


def failures(results: list[CheckResult], exceptions: list[dict]) -> list[CheckResult]:
    """Return failed build checks without a matching configured exception."""
    logged = _exception_reasons(exceptions)
    return [
        result
        for result in results
        if result.failing and not result.passed and (result.name, result.symbol) not in logged
    ]


def _report_value(result: CheckResult) -> str:
    if result.value is None:
        return "—"
    if result.name in {"first_timestamp", "last_timestamp"}:
        return _format_timestamp(result.value)
    if isinstance(result.value, bool):
        return "Yes" if result.value else "No"
    return str(result.value)


def render_report(results: list[CheckResult], cfg: dict) -> str:
    """Render the check summary, provenance, and timestamped details."""
    data = cfg["data"]
    symbols = ", ".join(sorted(data["symbols"]))
    seeds = ", ".join(str(seed) for seed in cfg.get("project", {}).get("seeds", []))
    lines = [
        "# Data quality report",
        "",
        f"- Config hash `{config_hash(cfg)}`",
        f"- Git commit `{git_commit()}`",
        f"- Source `{data['base_url']}`",
        f"- Raw archives in `{data['raw_dir']}`",
        f"- Symbols {symbols}, interval {data['interval']}, months {data['start_month']} to {data['end_month']}",
        f"- Absolute log-return threshold {cfg['quality']['outlier_abs_log_return']}",
    ]
    if seeds:
        lines.append(f"- Configured seeds {seeds}")
    lines.extend(["", "All timestamps are UTC."])

    logged = _exception_reasons(cfg["quality"]["exceptions"])
    by_symbol: dict[str, list[CheckResult]] = {}
    for result in results:
        by_symbol.setdefault(result.symbol, []).append(result)
    for symbol, checks in by_symbol.items():
        title = "All symbols" if symbol == "ALL" else symbol
        lines.extend(["", f"## {title}", "", "| Check | Value | Status |", "| --- | --- | --- |"])
        for check in checks:
            if not check.failing:
                status = "Info"
            elif check.passed:
                status = "Passed"
            elif (check.name, symbol) in logged:
                status = "Failed (logged exception)"
            else:
                status = "Failed"
            lines.append(f"| {_LABELS[check.name]} | {_report_value(check)} | {status} |")
        for check in checks:
            reason = logged.get((check.name, symbol)) if not check.passed else None
            if check.details or reason:
                lines.extend(["", f"### {_LABELS[check.name]}", ""])
                if reason:
                    lines.append(f"- Logged exception — {reason}")
                lines.extend(f"- {detail}" for detail in check.details)
    return "\n".join(lines) + "\n"
