"""AC1.9: the processed-data licence file carries the required credit."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_data_license_strings():
    text = (ROOT / "data" / "processed" / "DATA_LICENSE.md").read_text()
    for s in ["Binance Vision", "data.binance.vision", "CC BY-NC-SA 4.0", "non-commercial", "modified by TradeLens"]:
        assert s in text, s


def test_ai_log_exists_with_dated_template():
    text = (ROOT / "notes" / "ai_log.md").read_text()
    assert "2026-12-04" in text
