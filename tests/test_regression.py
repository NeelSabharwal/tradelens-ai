"""EXT-Q1 (owner, 5 Dec 2026; SPEC §1.1 E4/E5): the regression layer, a historical fit only.

- Next-24 h realised volatility: OLS, ridge and lasso against the persistence baseline (last 24 h realised volatility).
- Next-hour return sign: logistic regression, ROC AUC with 24 h moving-block bootstrap intervals.
- Features at hour t use only bars with open_time <= t. Scalers and coefficients are fitted on train only, and penalties
  are chosen on val. The test split is sealed until the frozen run. Results are never shown in the app or as a forecast.
Fixtures only: synthetic klines, never the real test split.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_squared_error, roc_auc_score

from tests.quant_fixtures import poison_after, random_walk
from tests.test_results import _small_cfg, _write_klines
from tradelens import cards, guard, regression
from tradelens.config import load_config

CFG = load_config()
WINDOWS = {"ret_h": 12, "rv_h": 4, "rv_long_h": 12, "er_h": 12, "relvol_h": 4, "relvol_median_h": 24}


def _cfg(base=CFG, horizon=4):
    cfg = copy.deepcopy(base)
    cfg["regimes"]["windows"] = dict(WINDOWS)
    cfg["regression"]["horizon_h"] = horizon
    cfg["regression"]["bootstrap"]["n"] = 50
    return cfg


def _walk(n=400, seed=1, missing_at=(150,)):
    df = random_walk(n, seed=seed, missing_at=missing_at)
    df["split"] = np.where(np.arange(n) < n // 2, "train", np.where(np.arange(n) < 3 * n // 4, "val", "test"))
    return df


# ---------- config ----------


def test_config_block():
    r = CFG["regression"]
    assert r["horizon_h"] == 24 and r["splits"] == ["train", "val"]
    assert r["vol_models"] == ["ols", "ridge", "lasso"]
    assert r["bootstrap"]["block_h"] == 24 and r["bootstrap"]["seed"] == 42
    assert r["dir"] == "artifacts/regression"
    assert set(r["features"]) >= {"f1", "f2", "f3", "f4", "f5"}


# ---------- frame: features, targets, no look-ahead ----------


def test_targets_and_persistence_hand_computed():
    cfg = _cfg(horizon=4)
    df = _walk(missing_at=())
    frame = regression.regression_frame(df, cfg).set_index("open_time")
    r = np.log(df["close"]).diff().to_numpy()
    t = 100
    row = frame.loc[df.loc[t, "open_time"]]
    assert row["y_vol"] == pytest.approx(np.log(np.sqrt(np.sum(r[t + 1 : t + 5] ** 2))))
    assert row["persistence"] == pytest.approx(np.log(np.sqrt(np.sum(r[t - 3 : t + 1] ** 2))))
    assert row["y_dir"] == int(r[t + 1] > 0)
    assert row["r1"] == pytest.approx(r[t]) and row["abs_r1"] == pytest.approx(abs(r[t]))


@pytest.mark.parametrize("seed", [1, 2])
def test_features_never_use_later_bars(seed):
    """`regression_features` keeps one row per bar, so features can be compared after poisoning."""
    cfg = _cfg()
    df = _walk(seed=seed)
    full = regression.regression_features(df, cfg)
    assert full.index.equals(df.index)
    assert list(full.columns) == cfg["regression"]["features"] + ["persistence"]
    rng = np.random.default_rng(seed)
    for t in rng.choice(np.arange(60, 180), size=20, replace=False):
        poisoned = regression.regression_features(poison_after(df, t), cfg)
        pd.testing.assert_series_equal(full.loc[t], poisoned.loc[t], check_names=False)


def test_target_windows_stay_inside_one_split_and_skip_missing_bars():
    cfg = _cfg(horizon=4)
    df = _walk(missing_at=(150,))
    frame = regression.regression_frame(df, cfg)
    times = df.set_index("open_time")
    pos = {ms: i for i, ms in enumerate(df["open_time"])}
    for ms, split in zip(frame["open_time"], frame["split"], strict=True):
        i = pos[ms]
        window = times.iloc[i + 1 : i + 5]
        assert len(window) == 4 and window["split"].eq(split).all()  # never labelled with the next split's bars
        assert not window["missing"].any()
    # the last train hours, whose 4-bar target window reaches into val, are dropped
    last_train = df.index[df["split"].eq("train")][-1]
    assert df.loc[last_train - 3 : last_train, "open_time"].isin(frame["open_time"]).sum() == 0
    assert np.isfinite(frame.select_dtypes("number")).all().all()


# ---------- fitting on train, choosing on val ----------


def _two_symbol_frame(cfg, seed=3, poison_test=False):
    frames = []
    for i, sym in enumerate(["BTCUSDT", "ETHUSDT"]):
        df = _walk(n=600, seed=seed + i, missing_at=())
        df["symbol"] = sym
        if poison_test:
            t = df["split"].eq("test")
            df.loc[t, ["open", "high", "low", "close"]] *= 50
        frames.append(regression.regression_frame(df, cfg))
    return pd.concat(frames, ignore_index=True)


def test_scaler_and_coefficients_use_train_rows_only():
    cfg = _cfg()
    clean = _two_symbol_frame(cfg)
    poisoned = _two_symbol_frame(cfg, poison_test=True)
    a = regression.fit_vol_models(clean, cfg)
    b = regression.fit_vol_models(poisoned, cfg)
    feats = cfg["regression"]["features"]
    for key, fit in a.items():
        scaler = fit["pipeline"][0]
        train = clean.loc[clean["symbol"].eq(key[0]) & clean["split"].eq("train"), feats]
        np.testing.assert_allclose(scaler.mean_, train.mean().to_numpy())
        np.testing.assert_array_equal(fit["pipeline"][-1].coef_, b[key]["pipeline"][-1].coef_)
        assert fit["alpha"] == b[key]["alpha"]
    d1 = regression.fit_direction(clean, cfg)
    d2 = regression.fit_direction(poisoned, cfg)
    for sym in d1:
        np.testing.assert_array_equal(d1[sym]["pipeline"][-1].coef_, d2[sym]["pipeline"][-1].coef_)


def test_penalty_is_chosen_on_val_by_rmse():
    cfg = _cfg()
    frame = _two_symbol_frame(cfg)
    fits = regression.fit_vol_models(frame, cfg)
    feats = cfg["regression"]["features"]
    sym = "BTCUSDT"
    val = frame.loc[frame["symbol"].eq(sym) & frame["split"].eq("val")]
    chosen = fits[(sym, "ridge")]["alpha"]
    assert chosen in cfg["regression"]["alphas"]
    best = []
    for alpha in cfg["regression"]["alphas"]:
        refit = regression.fit_vol_models(frame, {**cfg, "regression": {**cfg["regression"], "alphas": [alpha]}})
        pipe = refit[(sym, "ridge")]["pipeline"]
        best.append(mean_squared_error(val["y_vol"], pipe.predict(val[feats])) ** 0.5)
    assert chosen == cfg["regression"]["alphas"][int(np.argmin(best))]
    assert fits[(sym, "ols")]["alpha"] is None


def test_vol_table_includes_persistence_and_scores_each_split():
    cfg = _cfg()
    frame = _two_symbol_frame(cfg)
    fits = regression.fit_vol_models(frame, cfg)
    table = regression.vol_table(frame, fits, cfg, ["train", "val"])
    assert list(table.columns) == ["symbol", "split", "model", "n", "rmse", "mae", "r2"]
    assert set(table["model"]) == {"persistence", "ols", "ridge", "lasso"}
    assert set(table["split"]) == {"train", "val"}
    row = table.set_index(["symbol", "split", "model"]).loc[("ETHUSDT", "val", "persistence")]
    val = frame.loc[frame["symbol"].eq("ETHUSDT") & frame["split"].eq("val")]
    assert row["rmse"] == pytest.approx(mean_squared_error(val["y_vol"], val["persistence"]) ** 0.5)
    assert row["n"] == len(val)


# ---------- direction AUC with block-bootstrap intervals ----------


def test_block_bootstrap_auc_interval():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    score = y + rng.normal(0, 2, 2000)
    auc, lo, hi = regression.block_bootstrap_auc(y, score, block_h=24, n=200, seed=42)
    assert auc == pytest.approx(roc_auc_score(y, score))
    assert lo < auc < hi and 0.5 < lo
    assert regression.block_bootstrap_auc(y, score, block_h=24, n=200, seed=42) == (auc, lo, hi)  # deterministic


def test_direction_table_columns():
    cfg = _cfg()
    frame = _two_symbol_frame(cfg)
    table = regression.direction_table(frame, regression.fit_direction(frame, cfg), cfg, ["train", "val"])
    assert list(table.columns) == ["symbol", "split", "model", "n", "auc", "auc_lo", "auc_hi", "base_rate", "C"]
    assert (table["auc_lo"] <= table["auc"]).all() and (table["auc"] <= table["auc_hi"]).all()


# ---------- pipeline (sealed test split, provenance, wording) ----------


@pytest.fixture
def small(tmp_path):
    cfg = _small_cfg(tmp_path)
    cfg["regimes"]["windows"] = {
        "ret_h": 24,
        "rv_h": 6,
        "rv_long_h": 24,
        "er_h": 24,
        "relvol_h": 6,
        "relvol_median_h": 48,
    }
    cfg["regression"]["dir"] = str(tmp_path / "regression")
    cfg["regression"]["bootstrap"]["n"] = 30
    _write_klines(cfg)
    return cfg


def test_run_regression_writes_tables_with_provenance(small):
    out = regression.run_regression(small)
    d = Path(small["regression"]["dir"])
    for name in ("vol.parquet", "direction.parquet", "coefficients.parquet", "model.json"):
        assert (d / name).is_file(), name
    meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
    for key in ("config_hash", "git_commit", "seed", "splits", "alphas", "C", "n_rows"):
        assert key in meta, key
    assert set(pd.read_parquet(d / "vol.parquet")["split"]) == {"train", "val"}
    assert set(pd.read_parquet(d / "direction.parquet")["split"]) == {"train", "val"}
    summary = out["summary"]
    assert set(summary) == {"BTCUSDT", "ETHUSDT"}
    for values in summary.values():
        assert set(values) >= {"split", "ridge_rmse", "persistence_rmse", "auc", "auc_lo", "auc_hi"}
        assert values["split"] == "val"


def test_run_regression_is_byte_identical_and_ignores_test_rows(small, tmp_path):
    regression.run_regression(small)
    d = Path(small["regression"]["dir"])
    first = {p.name: p.read_bytes() for p in d.iterdir() if p.suffix == ".parquet"}
    regression.run_regression(small)
    assert {p.name: p.read_bytes() for p in d.iterdir() if p.suffix == ".parquet"} == first
    poisoned = copy.deepcopy(small)
    poisoned["data"]["processed_path"] = str(tmp_path / "poisoned.parquet")
    poisoned["regression"]["dir"] = str(tmp_path / "regression_poisoned")
    _write_klines(poisoned, poison_test=True)
    regression.run_regression(poisoned)
    other = Path(poisoned["regression"]["dir"])
    assert {p.name: p.read_bytes() for p in other.iterdir() if p.suffix == ".parquet"} == first


def test_test_split_is_sealed(small):
    with pytest.raises(guard.SealedSplitError):
        regression.run_regression(small, ["test"])
    assert not Path(small["regression"]["dir"]).exists()


def test_outputs_have_no_forecast_or_advice_wording(small):
    regression.run_regression(small)
    d = Path(small["regression"]["dir"])
    text = (d / "model.json").read_text(encoding="utf-8")
    for name in ("vol.parquet", "direction.parquet", "coefficients.parquet"):
        text += pd.read_parquet(d / name).to_csv()
    assert cards.forbidden_phrases(text, small) == []
    assert "predict" not in text.lower() and "forecast" not in text.lower()


def test_the_app_never_imports_the_regression_layer():
    repo = Path(__file__).resolve().parents[1]
    for path in [repo / "app/app.py", *(repo / "src/tradelens").glob("ask.py"), repo / "src/tradelens/app_ui.py"]:
        assert "regression" not in path.read_text(encoding="utf-8"), path


# ---------- frozen run and targets E4/E5 ----------


def test_frozen_quant_run_includes_the_regression_layer():
    repo = Path(__file__).resolve().parents[1]
    src = (repo / "scripts/run_test_eval.py").read_text(encoding="utf-8")
    assert 'regression.run_regression(cfg, ["test"])' in src
    assert '"regression"' in src  # archived with the other quant outputs and reported in the summary


def test_targets_e4_e5():
    from tradelens import targets

    by_id = {t["id"]: t for t in targets.TARGETS}
    payload = {
        "summary": {
            "regression": {
                "BTCUSDT": {"ridge_rmse": 0.30, "persistence_rmse": 0.35, "auc": 0.53},
                "ETHUSDT": {"ridge_rmse": 0.31, "persistence_rmse": 0.33, "auc": 0.51},
            }
        }
    }
    assert by_id["reg_vol_vs_persistence"]["source"] == "quant"
    assert by_id["reg_vol_vs_persistence"]["check"](payload) is True
    assert by_id["reg_direction_auc"]["check"](payload) is False  # ETH 0.51 < 0.52
    payload["summary"]["regression"]["ETHUSDT"]["ridge_rmse"] = 0.40
    assert by_id["reg_vol_vs_persistence"]["check"](payload) is False
    assert by_id["reg_vol_vs_persistence"]["check"]({"summary": {}}) is None  # pending until the frozen run
