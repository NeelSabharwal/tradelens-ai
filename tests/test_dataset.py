"""AC1.5 / AC1.6 / AC1.7: timestamps, reindexing without forward-fill, schema and splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from tests.conftest import HOUR_MS, T_2024_12_31_22, T_2025_01_01_00, kline_row
from tradelens.config import config_hash, load_config
from tradelens.data import (
    PROCESSED_COLUMNS,
    assign_split,
    build_klines,
    normalise_time_ms,
    read_kline_zip,
    reindex_hourly,
    write_parquet,
)


def utc_ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").value // 1_000_000)


def test_ms_and_us_rows_map_to_same_ms_value():
    ms = pd.Series([T_2025_01_01_00], dtype="int64")
    us = pd.Series([T_2025_01_01_00 * 1000], dtype="int64")
    out_ms = normalise_time_ms(ms)
    out_us = normalise_time_ms(us)
    assert int(out_ms[0]) == int(out_us[0]) == T_2025_01_01_00
    assert int(out_us[0]) % HOUR_MS == 0


def test_read_zip_with_microseconds(make_kline_zip):
    rows = [kline_row(T_2025_01_01_00 + i * HOUR_MS, unit="us") for i in range(3)]
    z = make_kline_zip("ETHUSDT-1h-2025-01.zip", rows)
    df = read_kline_zip(z, "ETHUSDT")
    assert "ignore" not in df.columns
    assert (df["symbol"] == "ETHUSDT").all()
    assert df["open_time"].tolist() == [T_2025_01_01_00 + i * HOUR_MS for i in range(3)]
    assert (df["close_time"] == df["open_time"] + HOUR_MS - 1).all()
    assert (df["open_time"] % HOUR_MS == 0).all()


def _raw(symbol: str, times: list[int], closes: list[float] | None = None) -> pd.DataFrame:
    from tradelens.data import rows_to_frame

    closes = closes or [100.0 + i for i in range(len(times))]
    return rows_to_frame([kline_row(t, c) for t, c in zip(times, closes, strict=True)], symbol)


def test_reindex_inserts_missing_hours_without_forward_fill():
    start = T_2024_12_31_22
    times = [start, start + HOUR_MS, start + 3 * HOUR_MS]  # hour start+2h missing
    df = reindex_hourly(_raw("BTCUSDT", times), start, start + 3 * HOUR_MS)
    assert len(df) == 4
    gap = df.iloc[2]
    assert bool(gap["missing"]) is True
    for col in ["open", "high", "low", "close", "volume"]:
        assert np.isnan(gap[col]), col  # never forward-filled
    assert int(gap["close_time"]) == int(gap["open_time"]) + HOUR_MS - 1
    assert not df["missing"].iloc[[0, 1, 3]].any()
    assert (np.diff(df["open_time"].to_numpy()) == HOUR_MS).all()


def test_reindex_drops_duplicates_keep_first():
    start = T_2024_12_31_22
    raw = _raw("BTCUSDT", [start, start, start + HOUR_MS], [1.0, 2.0, 3.0])
    df = reindex_hourly(raw, start, start + HOUR_MS)
    assert len(df) == 2
    assert df["close"].iloc[0] == 1.0


def test_assign_split_boundaries_follow_config():
    splits = load_config()["splits"]
    t = pd.Series(
        [
            utc_ms("2020-12-31 23:00"),
            utc_ms("2021-01-01 00:00"),
            utc_ms("2023-12-31 23:00"),
            utc_ms("2024-01-01 00:00"),
            utc_ms("2024-12-31 23:00"),
            utc_ms("2025-01-01 00:00"),
            utc_ms("2025-12-31 23:00"),
        ]
    )
    assert assign_split(t, splits).tolist() == ["warmup", "train", "train", "val", "val", "test", "test"]
    with pytest.raises(ValueError):
        assign_split(pd.Series([utc_ms("2026-01-01 00:00")]), splits)


def _small_cfg():
    cfg = load_config()
    cfg["data"]["start_month"] = "2024-12"
    cfg["data"]["end_month"] = "2025-01"
    return cfg


def test_build_klines_schema_shared_index_and_splits():
    cfg = _small_cfg()
    start, end = utc_ms("2024-12-01 00:00"), utc_ms("2025-01-31 23:00")
    all_hours = list(range(start, end + 1, HOUR_MS))
    btc = _raw("BTCUSDT", all_hours[:-5])  # BTC missing its last 5 hours
    eth = _raw("ETHUSDT", all_hours[10:])  # ETH missing its first 10 hours
    df = build_klines({"BTCUSDT": btc, "ETHUSDT": eth}, cfg)

    assert list(df.columns) == PROCESSED_COLUMNS
    assert df["open_time"].dtype == np.int64
    assert (df["open_time"] % HOUR_MS == 0).all()
    b = df[df.symbol == "BTCUSDT"]["open_time"].to_numpy()
    e = df[df.symbol == "ETHUSDT"]["open_time"].to_numpy()
    assert np.array_equal(b, e) and len(b) == len(all_hours)
    assert b[0] == start and b[-1] == end
    assert df[df.symbol == "BTCUSDT"]["missing"].sum() == 5
    assert df[df.symbol == "ETHUSDT"]["missing"].sum() == 10

    for split, bounds in cfg["splits"].items():
        part = df[(df.symbol == "BTCUSDT") & (df.split == split)]
        if part.empty:
            continue
        assert part["open_time"].min() >= utc_ms(bounds["start"])
        assert part["open_time"].max() <= utc_ms(bounds["end"]) + 23 * HOUR_MS
    assert set(df["split"]) == {"val", "test"}
    assert df[df.split == "test"]["open_time"].min() == utc_ms("2025-01-01 00:00")


def test_write_parquet_records_provenance(tmp_path):
    cfg = _small_cfg()
    start = utc_ms("2024-12-01 00:00")
    df = build_klines({"BTCUSDT": _raw("BTCUSDT", [start]), "ETHUSDT": _raw("ETHUSDT", [start])}, cfg)
    out = tmp_path / "klines_1h.parquet"
    write_parquet(df, out, cfg)
    meta = pq.read_schema(out).metadata
    assert meta[b"tradelens.config_hash"].decode() == config_hash(cfg)
    assert meta[b"tradelens.git_commit"]
    back = pd.read_parquet(out)
    assert list(back.columns) == PROCESSED_COLUMNS and len(back) == len(df)
