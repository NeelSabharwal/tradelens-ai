"""Regression tests from the M1 adversarial review (fix round 1)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import yaml

from tests.conftest import HOUR_MS, kline_row, write_kline_zip
from tradelens.config import load_config
from tradelens.data import ChecksumError, assign_split, read_verified_kline_zip, validate_splits

ROOT = Path(__file__).resolve().parents[1]
DEC_2024 = 1_733_011_200_000  # 2024-12-01 00:00 UTC


# --- Finding 1: hash and parse the same bytes -------------------------------------------------
def test_read_verified_kline_zip_parses_verified_bytes(tmp_path):
    z = write_kline_zip(tmp_path / "BTCUSDT-1h-2024-12.zip", [kline_row(DEC_2024)])
    df = read_verified_kline_zip(z, Path(str(z) + ".CHECKSUM"), "BTCUSDT")
    assert df["open_time"].tolist() == [DEC_2024]


def test_read_verified_kline_zip_rejects_mismatch(tmp_path):
    z = write_kline_zip(tmp_path / "BTCUSDT-1h-2024-12.zip", [kline_row(DEC_2024)])
    with open(z, "ab") as f:
        f.write(b"x")
    with pytest.raises(ChecksumError):
        read_verified_kline_zip(z, Path(str(z) + ".CHECKSUM"), "BTCUSDT")


# --- Finding 2: a failed rebuild keeps the existing dataset -------------------------------------
def _tmp_config(tmp_path: Path, bad_ohlc: bool) -> Path:
    cfg = load_config()
    raw = tmp_path / "raw"
    cfg["data"].update(
        start_month="2024-12",
        end_month="2024-12",
        raw_dir=str(raw),
        processed_path=str(tmp_path / "processed" / "klines_1h.parquet"),
        quality_report_path=str(tmp_path / "reports" / "data_quality.md"),
    )
    for sym in cfg["data"]["symbols"]:
        rows = [kline_row(DEC_2024 + i * HOUR_MS) for i in range(31 * 24)]
        if bad_ohlc and sym == "BTCUSDT":
            rows[5] = kline_row(DEC_2024 + 5 * HOUR_MS, high=1.0)
        write_kline_zip(raw / sym / f"{sym}-1h-2024-12.zip", rows)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))  # keep split order
    return path


def _run_build(monkeypatch, cfg_path: Path) -> int:
    monkeypatch.setenv("TRADELENS_CONFIG", str(cfg_path))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    sys.modules.pop("build_dataset", None)
    return importlib.import_module("build_dataset").main()


def test_failed_rebuild_preserves_existing_parquet(tmp_path, monkeypatch):
    cfg_path = _tmp_config(tmp_path, bad_ohlc=False)
    assert _run_build(monkeypatch, cfg_path) == 0
    out = tmp_path / "processed" / "klines_1h.parquet"
    good = out.read_bytes()

    cfg_path = _tmp_config(tmp_path, bad_ohlc=True)
    assert _run_build(monkeypatch, cfg_path) == 1
    assert out.read_bytes() == good
    report = (tmp_path / "reports" / "data_quality.md").read_text()
    assert "Failed" in report  # the failure report is still written


# --- Finding 5: split ranges must be ordered and disjoint ---------------------------------------
def test_config_splits_are_valid():
    validate_splits(load_config()["splits"])


@pytest.mark.parametrize(
    "splits",
    [
        {"train": {"start": "2021-01-01", "end": "2024-01-01"}, "test": {"start": "2024-01-01", "end": "2024-12-31"}},
        {"test": {"start": "2025-01-01", "end": "2025-12-31"}, "train": {"start": "2021-01-01", "end": "2023-12-31"}},
        {"train": {"start": "2023-12-31", "end": "2021-01-01"}},
    ],
    ids=["overlap", "out-of-order", "inverted"],
)
def test_invalid_splits_rejected(splits):
    with pytest.raises(ValueError):
        validate_splits(splits)
    import pandas as pd

    with pytest.raises(ValueError):
        assign_split(pd.Series([DEC_2024]), splits)


# --- Finding 4: deploy only from main ----------------------------------------------------------
def test_deploy_only_from_main():
    text = (ROOT / ".github" / "workflows" / "deploy-space.yml").read_text()
    assert "refs/heads/main" in text


# --- Finding 6: smoke app picks `auto` on ZeroGPU, decorator only for gpu ----------------------
def _smoke(monkeypatch):
    monkeypatch.setenv("TRADELENS_LLM_BACKEND", "extractive")
    monkeypatch.setitem(sys.modules, "spaces", None)
    monkeypatch.syspath_prepend(str(ROOT / "space_smoke"))
    sys.modules.pop("app", None)
    return importlib.import_module("app")


@pytest.mark.parametrize(
    "env,expected",
    [
        ({}, "cpu"),
        ({"SPACES_ZERO_GPU": "true"}, "auto"),
        ({"SPACES_ZERO_GPU": "true", "TRADELENS_LLM_BACKEND": "extractive"}, "extractive"),
        ({"TRADELENS_LLM_BACKEND": "gpu"}, "gpu"),
    ],
)
def test_default_backend_setting(monkeypatch, env, expected):
    app = _smoke(monkeypatch)
    assert app.default_backend_setting(env) == expected


@pytest.mark.parametrize(
    "backend,has_spaces,expected",
    [("gpu", True, True), ("gpu", False, False), ("cpu", True, False), ("extractive", True, False)],
)
def test_gpu_decorator_only_for_gpu_backend(monkeypatch, backend, has_spaces, expected):
    app = _smoke(monkeypatch)
    assert app.use_gpu_decorator(backend, has_spaces) is expected
