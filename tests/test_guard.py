"""T2.1 / AC2.10 — the sealed test split: nothing reads 2025 rows unless FREEZE=1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from tradelens import guard
from tradelens.config import load_config

HOUR_MS = 3_600_000
REPO = Path(__file__).resolve().parents[1]


def _toy_klines(path: Path) -> Path:
    """Four bars per split (warm-up, train, val, test) around each split boundary."""
    rows = []
    stamps = {
        "warmup": ["2020-12-31 22:00", "2020-12-31 23:00"],
        "train": ["2021-01-01 00:00", "2023-12-31 23:00"],
        "val": ["2024-01-01 00:00", "2024-12-31 23:00"],
        "test": ["2025-01-01 00:00", "2025-12-31 23:00"],
    }
    for symbol in ("BTCUSDT", "ETHUSDT"):
        for split, times in stamps.items():
            for ts in times:
                ms = int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000)
                rows.append({"symbol": symbol, "open_time": ms, "close": 100.0, "missing": False, "split": split})
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


@pytest.fixture
def toy_parquet(tmp_path):
    return _toy_klines(tmp_path / "klines.parquet")


@pytest.fixture
def cfg():
    return load_config()


def test_freeze_unset_in_tests():
    """conftest removes FREEZE for every test, so a developer shell with FREEZE=1 cannot leak into the suite."""
    assert not guard.is_frozen()


@pytest.mark.parametrize("value", ["", "0", "true", "yes", "freeze", " 1", "2"])
def test_only_exact_one_unfreezes(monkeypatch, value):
    monkeypatch.setenv("FREEZE", value)
    assert not guard.is_frozen()
    with pytest.raises(guard.SealedSplitError):
        guard.check_split("test")


def test_check_split_test_raises_without_freeze():
    with pytest.raises(guard.SealedSplitError, match="FREEZE"):
        guard.check_split("test")
    with pytest.raises(guard.SealedSplitError):
        guard.check_splits(["train", "test"])


@pytest.mark.parametrize("split", ["warmup", "train", "val"])
def test_open_splits_pass(split):
    guard.check_split(split)


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        guard.check_split("validation")


def test_check_split_test_allowed_with_freeze(monkeypatch):
    monkeypatch.setenv("FREEZE", "1")
    assert guard.is_frozen()
    guard.check_split("test")


def test_sealed_error_is_not_swallowed_by_value_error_handlers():
    """A caller catching ValueError for bad input must not silently skip the guard."""
    assert not issubclass(guard.SealedSplitError, ValueError)


def test_require_frozen_for_sealed_files(monkeypatch):
    with pytest.raises(guard.SealedSplitError, match="eval/rag_test.yaml"):
        guard.require_frozen("eval/rag_test.yaml")
    monkeypatch.setenv("FREEZE", "1")
    guard.require_frozen("eval/rag_test.yaml")


def test_load_klines_train_val_never_returns_test_rows(cfg, toy_parquet):
    df = guard.load_klines(cfg, ["train", "val"], path=toy_parquet)
    assert set(df["split"]) == {"warmup", "train", "val"}
    last_val_ms = int(pd.Timestamp("2024-12-31 23:00", tz="UTC").timestamp() * 1000)
    assert df["open_time"].max() == last_val_ms


def test_load_klines_train_only_stops_at_train_end(cfg, toy_parquet):
    df = guard.load_klines(cfg, ["train"], path=toy_parquet)
    assert set(df["split"]) == {"warmup", "train"}


def test_load_klines_test_raises_without_freeze(cfg, toy_parquet):
    with pytest.raises(guard.SealedSplitError):
        guard.load_klines(cfg, ["test"], path=toy_parquet)
    with pytest.raises(guard.SealedSplitError):
        guard.load_klines(cfg, ["val", "test"], path=toy_parquet)


def test_load_klines_test_with_freeze_includes_history(monkeypatch, cfg, toy_parquet):
    monkeypatch.setenv("FREEZE", "1")
    df = guard.load_klines(cfg, ["test"], path=toy_parquet)
    assert set(df["split"]) == {"warmup", "train", "val", "test"}


def test_load_klines_cuts_by_time_not_only_by_label(cfg, tmp_path):
    """A row after the val end is dropped even if its split label were wrong."""
    path = _toy_klines(tmp_path / "k.parquet")
    df = pd.read_parquet(path)
    df.loc[df["split"] == "test", "split"] = "val"  # corrupted label
    df.to_parquet(path, index=False)
    out = guard.load_klines(cfg, ["val"], path=path)
    last_val_ms = int(pd.Timestamp("2024-12-31 23:00", tz="UTC").timestamp() * 1000)
    assert out["open_time"].max() == last_val_ms


def test_ci_workflow_never_sets_freeze():
    ci = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text())
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    assert "FREEZE" not in str(ci.get("env", {}))
    for job in ci["jobs"].values():
        assert "FREEZE" not in job.get("env", {})
        for step in job["steps"]:
            assert "FREEZE=" not in str(step.get("run", ""))
            assert "FREEZE" not in step.get("env", {})
    assert "FREEZE: " not in text and "FREEZE=1" not in text
