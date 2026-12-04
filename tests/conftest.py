"""Shared fixtures: tiny synthetic Binance kline files (no network, no real data)."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

HOUR_MS = 3_600_000
# 2024-12-31 22:00 UTC and 2025-01-01 00:00 UTC in ms
T_2024_12_31_22 = 1_735_682_400_000
T_2025_01_01_00 = 1_735_689_600_000


def kline_row(open_time: int, close: float = 100.0, unit: str = "ms", **over) -> list:
    """One headerless 12-column Binance spot kline row (doc 02 §A2)."""
    mult = 1000 if unit == "us" else 1
    step = HOUR_MS * mult
    row = {
        "open_time": open_time * mult,
        "open": close - 1,
        "high": close + 2,
        "low": close - 2,
        "close": close,
        "volume": 10.0,
        "close_time": open_time * mult + step - 1,
        "quote_asset_volume": 1000.0,
        "number_of_trades": 50,
        "taker_buy_base": 4.0,
        "taker_buy_quote": 400.0,
        "ignore": 0,
    }
    row.update(over)
    return list(row.values())


def write_kline_zip(path: Path, rows: list[list]) -> Path:
    """Write rows as a headerless CSV inside a zip named like Binance's, plus a .CHECKSUM file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_name = path.name.replace(".zip", ".csv")
    body = "\n".join(",".join(str(v) for v in r) for r in rows) + "\n"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(csv_name, body)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(str(path) + ".CHECKSUM").write_text(f"{digest}  {path.name}\n")
    return path


@pytest.fixture
def make_kline_zip(tmp_path):
    def _make(name: str, rows: list[list]) -> Path:
        return write_kline_zip(tmp_path / "raw" / name, rows)

    return _make


@pytest.fixture(autouse=True)
def _sealed_test_split(monkeypatch):
    """AC2.10: tests always run with the test split sealed, whatever the developer's shell has."""
    monkeypatch.delenv("FREEZE", raising=False)
