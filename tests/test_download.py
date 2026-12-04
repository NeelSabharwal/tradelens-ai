"""AC1.3 / AC1.4: URL building, checksum verification, skip-if-present, retries."""

from __future__ import annotations

import hashlib

import pytest

from tests.conftest import kline_row, write_kline_zip
from tradelens.config import load_config
from tradelens.data import (
    ChecksumError,
    checksum_url,
    download_month,
    kline_url,
    month_range,
    read_checksum,
    verify_checksum,
)

BASE = "https://data.binance.vision/data/spot/monthly/klines"


def test_month_range_inclusive():
    assert month_range("2020-11", "2021-02") == ["2020-11", "2020-12", "2021-01", "2021-02"]
    assert len(month_range("2020-12", "2025-12")) == 61


def test_urls_are_built_directly():
    assert (
        kline_url(BASE, "BTCUSDT", "1h", "2024-01")
        == f"{BASE}/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip"
    )
    assert checksum_url(BASE, "ETHUSDT", "1h", "2025-01") == (
        f"{BASE}/ETHUSDT/1h/ETHUSDT-1h-2025-01.zip.CHECKSUM"
    )


def test_checksum_ok(make_kline_zip):
    z = make_kline_zip("BTCUSDT-1h-2024-01.zip", [kline_row(1_704_067_200_000)])
    assert len(read_checksum(str(z) + ".CHECKSUM")) == 64
    verify_checksum(z, str(z) + ".CHECKSUM")  # no exception


def test_checksum_mismatch_raises(make_kline_zip):
    z = make_kline_zip("BTCUSDT-1h-2024-01.zip", [kline_row(1_704_067_200_000)])
    with open(z, "ab") as f:  # corrupt the zip after its checksum was written
        f.write(b"tampered")
    with pytest.raises(ChecksumError):
        verify_checksum(z, str(z) + ".CHECKSUM")


class FakeResponse:
    def __init__(self, content: bytes, status: int = 200):
        self.content = content
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Serves zip/CHECKSUM bytes by URL; can fail the first N calls."""

    def __init__(self, files: dict[str, bytes], fail_first: int = 0):
        self.files = files
        self.fail_first = fail_first
        self.calls: list[str] = []

    def get(self, url, timeout=None, **kwargs):
        self.calls.append(url)
        if self.fail_first > 0:
            self.fail_first -= 1
            raise ConnectionError("simulated network error")
        return FakeResponse(self.files[url])


def _served_files(tmp_path, tamper: bool = False):
    src = write_kline_zip(tmp_path / "src" / "BTCUSDT-1h-2024-01.zip", [kline_row(1_704_067_200_000)])
    zip_bytes = src.read_bytes()
    with open(str(src) + ".CHECKSUM", "rb") as f:
        chk_bytes = f.read()
    if tamper:
        zip_bytes = zip_bytes + b"x"
    return {
        kline_url(BASE, "BTCUSDT", "1h", "2024-01"): zip_bytes,
        checksum_url(BASE, "BTCUSDT", "1h", "2024-01"): chk_bytes,
    }


def _data_cfg():
    d = dict(load_config()["data"])
    d["base_url"] = BASE
    return d


def test_download_then_skip_if_present(tmp_path):
    session = FakeSession(_served_files(tmp_path))
    raw = tmp_path / "raw"
    p = download_month("BTCUSDT", "2024-01", _data_cfg(), raw, session=session, sleep=lambda s: None)
    assert p.exists() and p.name == "BTCUSDT-1h-2024-01.zip"
    assert len(session.calls) == 2

    class NoNetwork:
        def get(self, *a, **k):
            raise AssertionError("must not download a verified file again")

    p2 = download_month("BTCUSDT", "2024-01", _data_cfg(), raw, session=NoNetwork(), sleep=lambda s: None)
    assert p2 == p


def test_download_retries_with_backoff(tmp_path):
    session = FakeSession(_served_files(tmp_path), fail_first=2)
    sleeps: list[float] = []
    p = download_month("BTCUSDT", "2024-01", _data_cfg(), tmp_path / "raw", session=session, sleep=sleeps.append)
    assert p.exists()
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0] > 0


def test_download_mismatch_raises_and_file_not_used(tmp_path):
    session = FakeSession(_served_files(tmp_path, tamper=True))
    raw = tmp_path / "raw"
    with pytest.raises(ChecksumError):
        download_month("BTCUSDT", "2024-01", _data_cfg(), raw, session=session, sleep=lambda s: None)
    assert not (raw / "BTCUSDT" / "BTCUSDT-1h-2024-01.zip").exists()
    assert not list(raw.rglob("*.zip"))


def test_sha256_helper_matches_hashlib(make_kline_zip):
    from tradelens.data import sha256_file

    z = make_kline_zip("ETHUSDT-1h-2024-01.zip", [kline_row(1_704_067_200_000)])
    assert sha256_file(z) == hashlib.sha256(z.read_bytes()).hexdigest()
