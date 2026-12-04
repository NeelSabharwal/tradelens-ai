"""AC1.8: data-quality checks, report content and failure handling."""

from __future__ import annotations

import pandas as pd

from tests.conftest import HOUR_MS, kline_row
from tradelens.config import load_config
from tradelens.data import build_klines, rows_to_frame
from tradelens.quality import failures, render_report, run_quality_checks


def utc_ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").value // 1_000_000)


def _cfg():
    cfg = load_config()
    cfg["data"]["start_month"] = "2024-12"
    cfg["data"]["end_month"] = "2024-12"
    return cfg


def _hours():
    start = utc_ms("2024-12-01 00:00")
    return [start + i * HOUR_MS for i in range(31 * 24)]


def _frames(btc_rows=None, eth_rows=None):
    hours = _hours()
    btc_rows = btc_rows or [kline_row(t, 100.0) for t in hours]
    eth_rows = eth_rows or [kline_row(t, 50.0) for t in hours]
    return {"BTCUSDT": rows_to_frame(btc_rows, "BTCUSDT"), "ETHUSDT": rows_to_frame(eth_rows, "ETHUSDT")}


def _run(raw, cfg=None):
    cfg = cfg or _cfg()
    processed = build_klines(raw, cfg)
    return run_quality_checks(raw, processed, cfg), cfg


def by(results, name, symbol):
    return next(r for r in results if r.name == name and r.symbol == symbol)


def test_clean_data_passes_and_report_lists_every_check():
    results, cfg = _run(_frames())
    assert failures(results, cfg["quality"]["exceptions"]) == []
    report = render_report(results, cfg)
    for word in [
        "BTCUSDT",
        "ETHUSDT",
        "rows",
        "duplicates",
        "missing hours",
        "gaps",
        "OHLC",
        "log-return",
        "first",
        "last",
        "alignment",
    ]:
        assert word.lower() in report.lower(), word


def test_gaps_listed_and_duplicates_counted_but_not_failures():
    hours = _hours()
    rows = [kline_row(t, 100.0) for i, t in enumerate(hours) if i not in (5, 6, 7, 100)]
    rows.append(kline_row(hours[0], 100.0))  # one duplicate
    results, cfg = _run(_frames(btc_rows=rows))
    assert by(results, "missing_hours", "BTCUSDT").value == 4
    assert by(results, "duplicates", "BTCUSDT").value == 1
    gaps = by(results, "gaps", "BTCUSDT")
    assert len(gaps.details) == 1  # only the 3-hour gap is > 1 h
    assert failures(results, cfg["quality"]["exceptions"]) == []
    report = render_report(results, cfg)
    assert "2024-12-01 05:00" in report  # the gap start is printed


def test_ohlc_violation_fails_unless_logged_exception():
    hours = _hours()
    rows = [kline_row(t, 100.0) for t in hours]
    rows[10] = kline_row(hours[10], 100.0, high=90.0)  # high < close
    results, cfg = _run(_frames(btc_rows=rows))
    failed = failures(results, cfg["quality"]["exceptions"])
    assert [(r.name, r.symbol) for r in failed] == [("ohlc", "BTCUSDT")]

    exc = [{"check": "ohlc", "symbol": "BTCUSDT", "reason": "known bad print"}]
    assert failures(results, exc) == []


def test_outliers_flagged_but_kept():
    hours = _hours()
    closes = [100.0] * len(hours)
    closes[50] = 130.0  # +26 % log-return jump, then back
    rows = [kline_row(t, c, open=c, high=c + 1, low=c - 1) for t, c in zip(hours, closes, strict=True)]
    results, cfg = _run(_frames(btc_rows=rows))
    out = by(results, "outliers", "BTCUSDT")
    assert out.value == 2
    assert failures(results, cfg["quality"]["exceptions"]) == []


def test_taker_buy_above_volume_fails():
    hours = _hours()
    rows = [kline_row(t, 100.0) for t in hours]
    rows[3] = kline_row(hours[3], 100.0, taker_buy_base=99.0)
    results, cfg = _run(_frames(eth_rows=rows))
    assert [(r.name, r.symbol) for r in failures(results, [])] == [("taker_le_volume", "ETHUSDT")]
