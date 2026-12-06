"""EXT-Q2 (owner, 5 Dec 2026; SPEC §1.1 E6): regimes v2, a comparison of clustering methods.

- The same five regime features, clipped and scaled with bounds fitted on train only (`regimes.fit_regime_model`).
- K-Means, a Gaussian mixture, Ward and HDBSCAN are fitted on train only, at the K the M5 selection chose.
  Ward and HDBSCAN use a seeded train subsample, and every row is assigned to the nearest train-cluster centroid.
- Scored with silhouette, Davies-Bouldin and bootstrap ARI. The method is chosen on train with a fixed rule.
  The test split is scored only in the frozen run.
- PCA scree and loadings; UMAP is a plot only.
Fixtures only: synthetic klines and blobs, never the real test split.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from tests.test_results import _small_cfg, _write_klines
from tradelens import guard, regimes_v2
from tradelens.config import load_config

CFG = load_config()
METHODS = ["kmeans", "gmm", "ward", "hdbscan"]


def _cfg(base=CFG):
    cfg = copy.deepcopy(base)
    cfg["regimes_v2"]["bootstrap"]["n"] = 4
    cfg["regimes_v2"]["fit_sample"] = 400
    cfg["regimes_v2"]["hdbscan_min_cluster_size"] = 20
    cfg["regimes_v2"]["silhouette_sample"] = 500
    cfg["regimes_v2"]["umap"]["enabled"] = False
    return cfg


def _blobs(n=900, k=3, seed=0):
    X, y = make_blobs(n_samples=n, centers=k, n_features=5, cluster_std=0.6, random_state=seed)
    return X, y


def test_config_block():
    r = CFG["regimes_v2"]
    assert r["methods"] == METHODS
    assert r["min_ari"] == 0.70  # SPEC §1.1 E6
    assert r["dir"] == "artifacts/regimes_v2"
    assert r["bootstrap"]["seed"] == 42 and r["umap"]["seed"] == 42


def test_scree_table():
    X, _ = _blobs()
    scree = regimes_v2.scree_table(X)
    assert list(scree.columns) == ["component", "explained_variance_ratio", "cumulative"]
    assert scree["component"].tolist() == ["PC1", "PC2", "PC3", "PC4", "PC5"]
    assert scree["explained_variance_ratio"].sum() == pytest.approx(1.0)
    assert scree["cumulative"].is_monotonic_increasing and scree["cumulative"].iloc[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("method", METHODS)
def test_each_method_labels_every_row_and_is_deterministic(method):
    cfg = _cfg()
    X, y = _blobs()
    a = regimes_v2.fit_method(method, X, 3, cfg)
    b = regimes_v2.fit_method(method, X, 3, cfg)
    labels = a.assign(X)
    assert labels.shape == (len(X),) and labels.min() >= 0  # no noise label left after assignment
    np.testing.assert_array_equal(labels, b.assign(X))
    from sklearn.metrics import adjusted_rand_score

    assert adjusted_rand_score(y, labels) > 0.9  # well-separated blobs are recovered by every method
    if method != "hdbscan":
        assert len(np.unique(labels)) == 3


def test_ward_and_hdbscan_fit_on_a_seeded_subsample():
    cfg = _cfg()
    X, _ = _blobs(n=900)
    model = regimes_v2.fit_method("ward", X, 3, cfg)
    assert model.n_fit == cfg["regimes_v2"]["fit_sample"]
    assert regimes_v2.fit_method("kmeans", X, 3, cfg).n_fit == len(X)


def test_compare_methods_table():
    cfg = _cfg()
    X, _ = _blobs()
    table = regimes_v2.compare_methods(X, 3, cfg)
    assert table["method"].tolist() == METHODS
    for col in ("n_clusters", "silhouette", "davies_bouldin", "ari_bootstrap", "min_share", "eligible"):
        assert col in table.columns, col
    assert (table["ari_bootstrap"] > 0.9).all()
    assert table["eligible"].all()


def test_choose_method_rule():
    cfg = _cfg()
    rows = pd.DataFrame(
        {
            "method": METHODS,
            "silhouette": [0.30, 0.31, 0.45, 0.50],
            "ari_bootstrap": [0.90, 0.95, 0.60, 0.80],
            "min_share": [0.10, 0.10, 0.10, 0.01],
        }
    ).assign(eligible=lambda t: (t["ari_bootstrap"] >= 0.70) & (t["min_share"] >= cfg["regimes"]["min_share"]))
    # ward fails ARI, hdbscan fails min share; gmm is within silhouette_tol of the best, so the earlier one wins
    assert regimes_v2.choose_method(rows, cfg) == "kmeans"
    rows.loc[1, "silhouette"] = 0.40
    assert regimes_v2.choose_method(rows, cfg) == "gmm"
    rows["eligible"] = False
    assert regimes_v2.choose_method(rows, cfg) == "kmeans"  # nothing eligible: keep the M5 method


# ---------- pipeline ----------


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
    cfg = _cfg(cfg)
    cfg["regimes_v2"]["dir"] = str(tmp_path / "regimes_v2")
    _write_klines(cfg)
    return cfg


def test_run_writes_tables_with_provenance(small):
    out = regimes_v2.run_regimes_v2(small, k=3)
    d = Path(small["regimes_v2"]["dir"])
    for name in ("methods.parquet", "scree.parquet", "loadings.parquet", "split_scores.parquet", "model.json"):
        assert (d / name).is_file(), name
    meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
    for key in ("config_hash", "git_commit", "seed", "k", "method", "n_train_rows"):
        assert key in meta, key
    scores = pd.read_parquet(d / "split_scores.parquet")
    assert set(scores["split"]) == {"train", "val"}
    assert list(scores.columns) == ["split", "method", "n", "silhouette", "davies_bouldin"]
    assert out["summary"]["method"] == meta["method"] and out["summary"]["split"] == "val"
    assert {"ari_bootstrap", "silhouette"} <= set(out["summary"])


def test_run_ignores_test_rows_and_is_byte_identical(small, tmp_path):
    regimes_v2.run_regimes_v2(small, k=3)
    d = Path(small["regimes_v2"]["dir"])
    first = {p.name: p.read_bytes() for p in d.iterdir() if p.suffix == ".parquet"}
    regimes_v2.run_regimes_v2(small, k=3)
    assert {p.name: p.read_bytes() for p in d.iterdir() if p.suffix == ".parquet"} == first
    poisoned = copy.deepcopy(small)
    poisoned["data"]["processed_path"] = str(tmp_path / "poisoned.parquet")
    poisoned["regimes_v2"]["dir"] = str(tmp_path / "v2_poisoned")
    _write_klines(poisoned, poison_test=True)
    regimes_v2.run_regimes_v2(poisoned, k=3)
    other = Path(poisoned["regimes_v2"]["dir"])
    assert {p.name: p.read_bytes() for p in other.iterdir() if p.suffix == ".parquet"} == first


def test_test_split_is_sealed(small):
    with pytest.raises(guard.SealedSplitError):
        regimes_v2.run_regimes_v2(small, ["test"], k=3)
    assert not Path(small["regimes_v2"]["dir"]).exists()


def test_k_defaults_to_the_m5_selection(small, monkeypatch):
    from tradelens import regimes

    calls = []
    monkeypatch.setattr(regimes, "choose_k", lambda table, cfg: calls.append(1) or 2)
    small["regimes"].update(k_range=[2, 3], n_init=2)
    small["regimes"]["bootstrap_ari"]["n"] = 2
    out = regimes_v2.run_regimes_v2(small)
    assert calls and json.loads((Path(out["dir"]) / "model.json").read_text())["k"] == 2


# ---------- frozen run and targets ----------


def test_frozen_quant_run_includes_regimes_v2():
    repo = Path(__file__).resolve().parents[1]
    src = (repo / "scripts/run_test_eval.py").read_text(encoding="utf-8")
    assert 'regimes_v2.run_regimes_v2(cfg, ["test"], k=regime_output["k"])' in src
    assert '"regimes_v2"' in src


def test_target_e6():
    from tradelens import targets

    by_id = {t["id"]: t for t in targets.TARGETS}
    ok = {"summary": {"regimes_v2": {"ari_bootstrap": 0.75, "silhouette": 0.12, "split": "test"}}}
    assert by_id["regimes_v2_stability"]["check"](ok) is True
    assert by_id["regimes_v2_test_silhouette"]["check"](ok) is True
    low = {"summary": {"regimes_v2": {"ari_bootstrap": 0.65, "silhouette": 0.05, "split": "test"}}}
    assert by_id["regimes_v2_stability"]["check"](low) is False
    assert by_id["regimes_v2_test_silhouette"]["check"](low) is False
    assert by_id["regimes_v2_stability"]["check"]({"summary": {}}) is None
