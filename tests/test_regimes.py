"""T5.1–T5.4 / AC5.1–AC5.5 — regime features, train-only preprocessing and K-Means, K selection, naming, tables."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.quant_fixtures import poison_after, random_walk, toy_frame
from tests.test_results import _small_cfg, _write_klines
from tradelens import guard, regimes, results
from tradelens.config import load_config

CFG = load_config()
FEATS = ["f1", "f2", "f3", "f4", "f5"]


def _small_windows(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["regimes"]["windows"] = {
        "ret_h": 12,
        "rv_h": 4,
        "rv_long_h": 12,
        "er_h": 12,
        "relvol_h": 4,
        "relvol_median_h": 24,
    }
    return cfg


# ---------- T5.1 features (AC5.1) ----------


def test_features_hand_computed():
    cfg = _small_windows(CFG)
    g = 0.01
    close = 100 * np.exp(g * np.arange(60))
    df = toy_frame(close)
    f = regimes.regime_features(df, cfg)
    assert list(f.columns) == FEATS and f.index.equals(df.index)
    t = 40
    assert f.loc[t, "f1"] == pytest.approx(12 * g)  # ln(P_t / P_{t-12})
    assert f.loc[t, "f4"] == pytest.approx(1.0)  # monotonic → efficiency ratio 1
    # f2 = ln sqrt(sum of the last 4 squared log returns)
    assert f.loc[t, "f2"] == pytest.approx(np.log(np.sqrt(4 * g**2)))
    # f3 = ln(RV_4 / (RV_12 * sqrt(4/12))) = 0 for constant returns
    assert f.loc[t, "f3"] == pytest.approx(0.0, abs=1e-12)
    # f5 = ln(qv_4 / median of qv_4 over the PRIOR 24 h, i.e. ending at t-1)
    qv = pd.Series(close * 10.0)
    qv4 = qv.rolling(4).sum()
    assert f.loc[t, "f5"] == pytest.approx(np.log(qv4[t] / qv4[t - 24 : t].median()))
    assert f.loc[:10, "f1"].isna().all()  # not enough history


def test_efficiency_ratio_choppy_is_low():
    cfg = _small_windows(CFG)
    close = 100 + np.tile([0.0, 1.0], 40)
    f = regimes.regime_features(toy_frame(close), cfg)
    assert f.loc[50, "f4"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("seed", [1, 2])
def test_features_shift_and_poison(seed):
    cfg = _small_windows(CFG)
    df = random_walk(400, seed=seed, missing_at=(150,))
    full = regimes.regime_features(df, cfg)
    rng = np.random.default_rng(seed)
    for t in rng.choice(np.arange(60, 399), size=50, replace=False):
        trunc = regimes.regime_features(df.iloc[: t + 1].copy(), cfg)
        pd.testing.assert_series_equal(full.loc[t], trunc.loc[t], check_names=False)
        poisoned = regimes.regime_features(poison_after(df, t), cfg)
        pd.testing.assert_series_equal(full.loc[t], poisoned.loc[t], check_names=False)


def test_window_with_missing_bar_is_nan():
    cfg = _small_windows(CFG)
    df = random_walk(200, seed=3, missing_at=(100,))
    f = regimes.regime_features(df, cfg)
    assert f.loc[100:112, "f1"].isna().all()  # f1 window (12 h) contains the missing bar
    assert f.loc[150, FEATS].notna().all()


# ---------- T5.2 train-only preprocessing (AC5.2, AC5.3) ----------


def _feature_frame(n_train=600, n_val=200, n_test=200, seed=0):
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=FEATS)
    split = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * n_test)
    return X, split


def test_fit_on_train_only_and_transform_others():
    X, split = _feature_frame()
    model = regimes.fit_regime_model(X[split == "train"], k=3, cfg=CFG)
    assert model.scaler.n_samples_seen_ == (split == "train").sum()
    lo, hi = model.bounds
    assert np.allclose(lo, X[split == "train"].quantile(0.01).to_numpy())
    assert np.allclose(hi, X[split == "train"].quantile(0.99).to_numpy())
    poisoned = X.copy()
    poisoned.loc[split != "train"] = 1e6  # extreme val/test values
    model2 = regimes.fit_regime_model(poisoned[split == "train"], k=3, cfg=CFG)
    assert np.allclose(model.kmeans.cluster_centers_, model2.kmeans.cluster_centers_)
    # val/test are clipped to TRAIN bounds before scaling
    z = model2.transform(poisoned[split == "val"])
    assert np.allclose(z, model2.scaler.transform(np.tile(hi, (len(z), 1))))


def test_predict_never_refits(monkeypatch):
    from sklearn.cluster import KMeans

    X, split = _feature_frame()
    model = regimes.fit_regime_model(X[split == "train"], k=3, cfg=CFG)
    calls = []
    monkeypatch.setattr(KMeans, "fit", lambda self, *a, **k: calls.append(1))
    monkeypatch.setattr(KMeans, "fit_predict", lambda self, *a, **k: calls.append(1))
    labels = model.predict(X[split == "test"])
    assert not calls and len(labels) == (split == "test").sum()
    assert (
        model.kmeans.n_init == CFG["regimes"]["n_init"] and model.kmeans.random_state == CFG["regimes"]["random_state"]
    )


# ---------- T5.3 K selection (AC5.4) ----------


def test_median_run_length():
    assert regimes.median_run_length(np.array([0, 0, 0, 1, 1, 0, 2, 2, 2, 2])) == 2.5  # runs 3, 2, 1, 4
    assert regimes.median_run_length(np.array([1, 1, 1, 1])) == 4


def test_k_selection_table_columns_and_range():
    X, split = _feature_frame(n_train=400)
    cfg = copy.deepcopy(CFG)
    cfg["regimes"]["bootstrap_ari"]["n"] = 3
    cfg["regimes"]["silhouette_sample"] = 300
    table = regimes.k_selection_table(X[split == "train"], np.zeros((split == "train").sum(), dtype=int), cfg)
    assert table["k"].tolist() == list(range(2, 9))
    for col in (
        "inertia",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "ari_bootstrap",
        "min_share",
        "median_run_h",
        "passes",
    ):
        assert col in table.columns, col


def test_choose_k_rule():
    t = pd.DataFrame(
        {
            "k": [2, 3, 4, 5],
            "silhouette": [0.30, 0.40, 0.39, 0.41],
            "passes": [True, True, True, False],  # stability + usability gate
        }
    )
    # best passing silhouette = 0.40 (k=3); smallest passing k within 0.02 of it: k=3 (k=2 is 0.10 below)
    assert regimes.choose_k(t, CFG) == 3
    t2 = t.assign(silhouette=[0.39, 0.40, 0.395, 0.5])
    assert regimes.choose_k(t2, CFG) == 2
    with pytest.raises(ValueError):
        regimes.choose_k(t.assign(passes=False), CFG)


# ---------- T5.4 naming, per-regime table (AC5.5) ----------


def test_names_are_descriptive_and_unique():
    cents = pd.DataFrame(
        {
            "f1": [0.10, -0.12, 0.0],
            "f2": [-3.0, -2.0, -4.0],
            "f3": [0.1, 0.4, -0.3],
            "f4": [0.6, 0.5, 0.05],
            "f5": [0.0, 0.5, -0.4],
        }
    )
    names = regimes.name_regimes(cents, train_median_f2=-3.0)
    assert len(set(names)) == 3
    for n in names:
        assert "predict" not in n.lower() and "buy" not in n.lower()


def test_per_regime_table_uses_regime_known_at_decision_time():
    close = np.array([100.0, 110.0, 99.0, 99.0, 108.9, 108.9])
    df = toy_frame(close)
    w = pd.Series([1, 1, 1, 1, 1, 1], index=df.index, dtype=float)  # always in the market
    reg = pd.Series([0, 1, 0, 1, 0, 1], index=df.index)
    tab = regimes.per_regime_table(df, w, reg, split="train", cfg=CFG, cost_bps=0)
    r = np.log(close[1:] / close[:-1])  # bar returns for bars 1..5
    # bar t+1 is attributed to the regime at t: regime 0 at t=0,2,4 → bars 1,3,5
    exp0 = np.mean([np.expm1(r[0]), np.expm1(r[2]), np.expm1(r[4])])
    row0 = tab.set_index("regime").loc[0]
    assert row0["hours"] == 3
    assert row0["mean_return"] == pytest.approx(exp0)
    for col in ("exposure", "sharpe", "hit_rate", "bh_mean_return", "ci_low", "ci_high"):
        assert col in tab.columns


# ---------- pipeline (sealed test split, provenance, determinism) ----------


@pytest.fixture
def small(tmp_path):
    cfg = _small_cfg(tmp_path)
    cfg["regimes"]["dir"] = str(tmp_path / "regimes")
    cfg["regimes"]["windows"] = {
        "ret_h": 24,
        "rv_h": 6,
        "rv_long_h": 24,
        "er_h": 24,
        "relvol_h": 6,
        "relvol_median_h": 48,
    }
    cfg["regimes"]["k_range"] = [2, 4]
    cfg["regimes"]["bootstrap_ari"]["n"] = 3
    cfg["regimes"]["silhouette_sample"] = 500
    cfg["regimes"]["ci"]["n_resamples"] = 50
    cfg["regimes"]["min_median_run_h"] = 1
    cfg["regimes"]["bootstrap_ari"]["min"] = 0.0
    _write_klines(cfg)
    results.run_results(cfg)
    return cfg


def test_run_regimes_writes_tables_with_provenance(small):
    out = regimes.run_regimes(small)
    d = Path(small["regimes"]["dir"])
    for name in (
        "k_selection.parquet",
        "centroids.parquet",
        "pca_loadings.parquet",
        "regime_share.parquet",
        "per_regime.parquet",
        "model.json",
        "pca.png",
    ):
        assert (d / name).exists(), name
    meta = json.loads((d / "model.json").read_text())
    for key in ("config_hash", "git_commit", "seed", "k", "n_train_rows", "names"):
        assert key in meta
    assert set(pd.read_parquet(d / "regime_share.parquet")["split"]) == {"train", "val"}
    assert set(pd.read_parquet(d / "per_regime.parquet")["split"]) <= {"train", "val"}
    assert out["k"] == meta["k"]


def test_run_regimes_byte_identical(small):
    regimes.run_regimes(small)
    d = Path(small["regimes"]["dir"])
    first = {p.name: p.read_bytes() for p in d.iterdir() if p.suffix in (".parquet", ".json")}
    regimes.run_regimes(small)
    assert {p.name: p.read_bytes() for p in d.iterdir() if p.suffix in (".parquet", ".json")} == first


def test_run_regimes_test_split_needs_freeze(small):
    with pytest.raises(guard.SealedSplitError):
        regimes.run_regimes(small, splits=["train", "val", "test"])


def test_train_artifacts_ignore_test_prices(small, tmp_path):
    regimes.run_regimes(small)
    d = Path(small["regimes"]["dir"])
    before = {p.name: p.read_bytes() for p in d.iterdir() if p.suffix == ".parquet"}
    _write_klines(small, poison_test=True)
    regimes.run_regimes(small)
    after = {p.name: p.read_bytes() for p in d.iterdir() if p.suffix == ".parquet"}
    assert after == before


# ---------- review round 1 ----------


def test_split_starts_flat_in_regime_table():
    """Turnover is split-local: the first in-split bar pays the entry cost, as in the headline backtest."""
    close = 100 * np.exp(0.01 * np.arange(8))
    df = toy_frame(close)
    df["split"] = ["train"] * 4 + ["val"] * 4
    w = pd.Series(1.0, index=df.index)
    reg = pd.Series(0, index=df.index)
    tab = regimes.per_regime_table(df, w, reg, split="val", cfg=CFG, cost_bps=12)
    simple = np.expm1(0.01)
    expected = np.mean([simple - 12e-4, simple, simple, simple])  # entry from flat at the first val bar
    assert tab.set_index("regime").loc[0, "mean_return"] == pytest.approx(expected)


def test_regime_ci_uses_contiguous_blocks_and_is_not_degenerate():
    rng = np.random.default_rng(0)
    n = 600
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = toy_frame(close)
    w = pd.Series(1.0, index=df.index)
    reg = pd.Series(rng.integers(0, 2, n), index=df.index)
    cfg = copy.deepcopy(CFG)
    cfg["regimes"]["ci"]["n_resamples"] = 200
    tab = regimes.per_regime_table(df, w, reg, split="train", cfg=cfg, cost_bps=0).set_index("regime")
    for g in (0, 1):
        assert tab.loc[g, "ci_low"] < tab.loc[g, "mean_return"] < tab.loc[g, "ci_high"]
    short = toy_frame(close[:30])  # fewer than 2 blocks of 24 h
    tab2 = regimes.per_regime_table(short, w[:30], reg[:30], split="train", cfg=cfg, cost_bps=0)
    assert tab2["ci_low"].isna().all() and tab2["ci_high"].isna().all()


def test_run_length_breaks_at_time_gaps():
    labels = np.zeros(12, dtype=int)
    times = np.r_[np.arange(6), np.arange(7, 13)] * 3_600_000  # one missing hour in the middle
    assert regimes.median_run_length(labels, times) == 6
    assert regimes.median_run_length(labels, np.arange(12) * 3_600_000) == 12


def test_per_regime_table_records_cost_and_ci_level():
    df = toy_frame(100 * np.exp(0.01 * np.arange(60)))
    tab = regimes.per_regime_table(df, pd.Series(1.0, index=df.index), pd.Series(0, index=df.index), "train", CFG, 12)
    assert (tab["cost_bps"] == 12).all() and (tab["ci_level"] == CFG["regimes"]["ci"]["level"]).all()
