"""T2.8 / AC2.10, AC2.11 — `make results` on train/val: tables, provenance, byte-identical rerun, sealed test split."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from tradelens import guard, patterns, results
from tradelens.config import config_hash, load_config

REPO = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def _small_cfg(tmp_path: Path) -> dict:
    """Real config with a tiny grid and short in-memory splits (the real split dates are untouched)."""
    cfg = copy.deepcopy(load_config())
    cfg["splits"] = {
        "warmup": {"start": "2021-01-01", "end": "2021-01-10"},
        "train": {"start": "2021-01-11", "end": "2021-02-28"},
        "val": {"start": "2021-03-01", "end": "2021-03-31"},
        "test": {"start": "2021-04-01", "end": "2021-04-15"},
    }
    cfg["patterns"]["p1_sma_cross"]["grid"] = [[12, 48], [24, 96]]
    cfg["patterns"]["p2_zscore"]["grid_n"] = [24]
    cfg["patterns"]["p2_zscore"]["grid_k"] = [1.5]
    cfg["patterns"]["p3_donchian"]["grid_n"] = [24]
    cfg["backtest"]["random_timing"]["n_series"] = 20
    cfg["event_study"]["bootstrap"]["n_resamples"] = 50
    cfg["data"]["processed_path"] = str(tmp_path / "klines.parquet")
    cfg["results"]["dir"] = str(tmp_path / "results")
    return cfg


def _label(ms: np.ndarray, cfg: dict) -> np.ndarray:
    out = np.empty(len(ms), dtype=object)
    for name, rng in cfg["splits"].items():
        lo = pd.Timestamp(rng["start"], tz="UTC").value // 1_000_000
        hi = (pd.Timestamp(rng["end"], tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000
        out[(ms >= lo) & (ms < hi)] = name
    return out


def _write_klines(cfg: dict, poison_test: bool = False) -> Path:
    start = pd.Timestamp(cfg["splits"]["warmup"]["start"], tz="UTC").value // 1_000_000
    end = (pd.Timestamp(cfg["splits"]["test"]["end"], tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000
    ms = np.arange(start, end, HOUR_MS, dtype="int64")
    frames = []
    for i, sym in enumerate(SYMBOLS):
        rng = np.random.default_rng(100 + i)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(ms))))
        df = pd.DataFrame(
            {
                "symbol": sym,
                "open_time": ms,
                "open": close,
                "high": close * 1.003,
                "low": close * 0.997,
                "close": close,
                "volume": 10.0,
                "close_time": ms + HOUR_MS - 1,
                "quote_asset_volume": close * 10,
                "number_of_trades": pd.array(np.full(len(ms), 5), dtype="Int64"),
                "taker_buy_base": 4.0,
                "taker_buy_quote": close * 4,
                "missing": False,
                "split": _label(ms, cfg),
            }
        )
        df.loc[300, "missing"] = True
        df.loc[300, ["open", "high", "low", "close", "volume", "quote_asset_volume"]] = np.nan
        if poison_test:
            t = df["split"] == "test"
            poisoned = df.loc[t, "close"].to_numpy() * 50
            for col in ("open", "high", "low", "close"):
                df.loc[t, col] = poisoned
        frames.append(df)
    path = Path(cfg["data"]["processed_path"])
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False)
    return path


@pytest.fixture
def cfg(tmp_path):
    c = _small_cfg(tmp_path)
    _write_klines(c)
    return c


def _files(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file()}


def test_cost_levels_include_base_and_sensitivity():
    assert results.cost_levels(load_config()) == [0, 5, 10, 12, 20]


def test_run_results_writes_tables(cfg):
    out = results.run_results(cfg)
    d = Path(cfg["results"]["dir"])
    for name in ("backtests.parquet", "baselines.parquet", "random_timing.parquet", "events.parquet",
                 "selection.json", "manifest.json"):
        assert (d / name).exists(), name
    assert set(out) >= {"backtests", "baselines", "random_timing", "events", "selection", "manifest"}

    bt = pd.read_parquet(d / "backtests.parquet")
    n_combos = len(patterns.grid(cfg))
    assert len(bt) == n_combos * len(SYMBOLS) * 2 * 5
    assert set(bt["split"]) == {"train", "val"}
    assert set(bt["cost_bps"]) == {0, 5, 10, 12, 20}
    for col in ("pattern", "params_id", "grid_index", "symbol", "split", "cost_bps", "sharpe", "cum_return",
                "max_drawdown", "n_trades", "costs_paid"):
        assert col in bt

    bl = pd.read_parquet(d / "baselines.parquet")
    assert set(bl["baseline"]) == {"buy_and_hold", "flat"}
    assert len(bl) == 2 * len(SYMBOLS) * 2 * 5

    rt = pd.read_parquet(d / "random_timing.parquet")
    assert len(rt) == n_combos * len(SYMBOLS) * 2
    assert set(rt["cost_bps"]) == {cfg["backtest"]["base_cost_bps"]}
    assert rt["sharpe_percentile"].between(0, 100).all()
    assert (rt["n_series"] == 20).all()

    ev = pd.read_parquet(d / "events.parquet")
    assert len(ev) == n_combos * len(SYMBOLS) * 2 * len(cfg["event_study"]["horizons"])


def test_no_test_rows_anywhere(cfg):
    results.run_results(cfg)
    d = Path(cfg["results"]["dir"])
    for p in d.glob("*.parquet"):
        df = pd.read_parquet(p)
        if "split" in df:
            assert "test" not in set(df["split"]), p.name


def test_provenance_in_every_artifact(cfg):
    results.run_results(cfg)
    d = Path(cfg["results"]["dir"])
    seed = str(cfg["backtest"]["random_timing"]["seed"])
    for p in d.glob("*.parquet"):
        meta = pq.read_schema(p).metadata
        assert meta[b"tradelens.config_hash"].decode() == config_hash(cfg)
        assert meta[b"tradelens.git_commit"]
        assert meta[b"tradelens.seed"].decode() == seed
    for name in ("selection.json", "manifest.json"):
        doc = json.loads((d / name).read_text())
        assert doc["provenance"]["config_hash"] == config_hash(cfg)
        assert "git_commit" in doc["provenance"] and "seed" in doc["provenance"]
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest["splits"] == ["train", "val"]
    assert len(manifest["data_sha256"]) == 64


def test_byte_identical_rerun(cfg):
    results.run_results(cfg)
    first = _files(Path(cfg["results"]["dir"]))
    results.run_results(cfg)
    assert _files(Path(cfg["results"]["dir"])) == first


def test_test_period_prices_do_not_change_train_val_outputs(cfg):
    """Pipeline-level look-ahead check: poisoning every 2025-like (test) price leaves train/val outputs identical."""
    results.run_results(cfg)
    clean = _files(Path(cfg["results"]["dir"]))
    _write_klines(cfg, poison_test=True)
    results.run_results(cfg)
    poisoned = _files(Path(cfg["results"]["dir"]))
    clean.pop("manifest.json")
    poisoned.pop("manifest.json")  # records the input file's sha256, which differs by design
    assert poisoned == clean


def test_selection_matches_best_val_sharpe(cfg):
    results.run_results(cfg)
    d = Path(cfg["results"]["dir"])
    bt = pd.read_parquet(d / "backtests.parquet")
    sel = json.loads((d / "selection.json").read_text())["selected"]
    base = cfg["backtest"]["base_cost_bps"]
    v = bt[(bt.split == "val") & (bt.cost_bps == base)]
    for item in sel:
        sub = v[(v.pattern == item["pattern"]) & (v.symbol == item["symbol"])]
        assert item["params_id"] == sub.sort_values(["sharpe", "grid_index"], ascending=[False, True]).iloc[0].params_id


def test_train_only_run_has_no_selection(cfg):
    out = results.run_results(cfg, splits=["train"])
    d = Path(cfg["results"]["dir"])
    assert json.loads((d / "selection.json").read_text())["selected"] == []
    assert set(pd.read_parquet(d / "backtests.parquet")["split"]) == {"train"}
    assert "selection" in out


def test_test_split_sealed_and_nothing_written(cfg):
    with pytest.raises(guard.SealedSplitError):
        results.run_results(cfg, splits=["val", "test"])
    assert not Path(cfg["results"]["dir"]).exists()


def test_default_splits_from_config(cfg):
    results.run_results(cfg)
    manifest = json.loads((Path(cfg["results"]["dir"]) / "manifest.json").read_text())
    assert manifest["splits"] == cfg["backtest"]["splits"]


def test_script_refuses_test_split_without_freeze():
    env = {k: v for k, v in __import__("os").environ.items() if k != "FREEZE"}
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_results.py"), "--splits", "test"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode != 0
    assert "FREEZE" in (proc.stderr + proc.stdout)


def test_makefile_has_results_target():
    text = (REPO / "Makefile").read_text()
    assert "\nresults:" in text and "scripts/run_results.py" in text
