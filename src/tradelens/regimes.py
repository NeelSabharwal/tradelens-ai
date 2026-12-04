"""Fit market regimes on training bars and summarize them across authorized splits."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from tradelens import backtest, features, guard, patterns, results
from tradelens.config import _REPO_ROOT, config_hash, git_commit
from tradelens.data import HOUR_MS

_FEATURES = ["f1", "f2", "f3", "f4", "f5"]
_BAR_KEYS = ["symbol", "open_time", "split"]
_REGIME_METRICS = {
    "regime": "int64",
    "hours": "int64",
    "attributed_hours": "int64",
    "exposure": "float64",
    "mean_return": "float64",
    "sharpe": "float64",
    "hit_rate": "float64",
    "bh_mean_return": "float64",
    "ci_low": "float64",
    "ci_high": "float64",
    "cost_bps": "float64",
    "ci_level": "float64",
}


def regime_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compute trailing features in one symbol's chronological bar order."""
    windows = cfg["regimes"]["windows"]
    missing = df["missing"].fillna(True)
    close = df["close"].astype(float).mask(missing)
    quote_volume = df["quote_asset_volume"].astype(float).mask(missing)
    ret_h = windows["ret_h"]
    rv_h = windows["rv_h"]
    rv_long_h = windows["rv_long_h"]
    er_h = windows["er_h"]

    squared_returns = features.log_returns(close).pow(2)
    rv = np.sqrt(squared_returns.rolling(rv_h).sum())
    rv_long = np.sqrt(squared_returns.rolling(rv_long_h).sum())
    path_length = close.diff().abs().rolling(er_h).sum()
    displacement = close.diff(er_h).abs()
    trailing_volume = quote_volume.rolling(windows["relvol_h"]).sum()
    median_volume = trailing_volume.shift(1).rolling(windows["relvol_median_h"]).median()

    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame(
            {
                "f1": np.log(close / close.shift(ret_h)).mask(features.window_unavailable(close.isna(), ret_h + 1)),
                "f2": np.log(rv),
                "f3": np.log(rv / (rv_long * np.sqrt(rv_h / rv_long_h))),
                "f4": (displacement / path_length).mask(path_length.eq(0), 0.0),
                "f5": np.log(trailing_volume / median_volume),
            },
            index=df.index,
        )


def _feature_values(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        X = X[_FEATURES]
    return np.asarray(X, dtype=float)


@dataclass(frozen=True)
class RegimeModel:
    bounds: tuple[np.ndarray, np.ndarray]
    scaler: StandardScaler
    kmeans: KMeans

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Clip to the training bounds and apply the fitted scaler."""
        return self.scaler.transform(np.clip(_feature_values(X), *self.bounds))

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Assign rows to the fitted regime centroids."""
        with threadpool_limits(limits=1):
            return self.kmeans.predict(self.transform(X))


def _fit_model(X: np.ndarray, k: int, settings: dict) -> RegimeModel:
    lower, upper = np.quantile(X, settings["winsor"], axis=0)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(np.clip(X, lower, upper))
    kmeans = KMeans(n_clusters=k, n_init=settings["n_init"], random_state=settings["random_state"])
    kmeans.fit(scaled)
    return RegimeModel((lower, upper), scaler, kmeans)


def fit_regime_model(X_train: pd.DataFrame | np.ndarray, k: int, cfg: dict) -> RegimeModel:
    """Fit the clipping bounds, scaler and centroids on training rows."""
    with threadpool_limits(limits=1):
        return _fit_model(_feature_values(X_train), k, cfg["regimes"])


def median_run_length(labels: np.ndarray, times: np.ndarray | pd.Series | None = None) -> float:
    """Return the median run length, breaking runs at gaps over one hour when times are given."""
    labels = np.asarray(labels)
    if not len(labels):
        return float("nan")
    ends = labels[1:] != labels[:-1]
    if times is not None:
        ends |= np.diff(times) > HOUR_MS
    boundaries = np.flatnonzero(ends) + 1
    return float(np.median(np.diff(np.r_[0, boundaries, len(labels)])))


def _min_median_run(X_train: pd.DataFrame | np.ndarray, labels: np.ndarray) -> float:
    if not isinstance(X_train, pd.DataFrame):
        return median_run_length(labels)
    ordered = X_train.assign(regime=labels)
    if "open_time" in ordered:
        ordered = ordered.sort_values("open_time", kind="stable")
    groups = ordered.groupby("symbol", sort=False) if "symbol" in ordered else [(None, ordered)]
    return min(
        (median_run_length(rows["regime"].to_numpy(), rows.get("open_time")) for _, rows in groups),
        default=float("nan"),
    )


def k_selection_table(
    X_train: pd.DataFrame | np.ndarray, labels_symbol_ignored: np.ndarray | None, cfg: dict
) -> pd.DataFrame:
    """Score each configured K using training rows and seeded resamples."""
    settings = cfg["regimes"]
    bootstrap = settings["bootstrap_ari"]
    X = _feature_values(X_train)
    n = len(X)
    k_min, k_max = settings["k_range"]
    if n < k_max:
        raise ValueError(f"K selection needs at least {k_max} complete training rows")
    sample_rng = np.random.default_rng(settings["random_state"])
    sample = sample_rng.choice(n, min(n, settings["silhouette_sample"]), replace=False)
    rows = []
    with threadpool_limits(limits=1):
        for k in range(k_min, k_max + 1):
            model = _fit_model(X, k, settings)
            scaled = model.transform(X)
            labels = model.kmeans.labels_
            min_share = np.bincount(labels, minlength=k).min() / n
            median_run = _min_median_run(X_train, labels)

            bootstrap_rng = np.random.default_rng(bootstrap["seed"])
            ari_scores = []
            for _ in range(bootstrap["n"]):
                resample = X[bootstrap_rng.integers(n, size=n)]
                boot_model = _fit_model(resample, k, settings)
                boot_labels = boot_model.kmeans.predict(boot_model.transform(X))
                ari_scores.append(adjusted_rand_score(labels, boot_labels))
            ari = float(np.mean(ari_scores))

            silhouette = davies_bouldin = calinski_harabasz = float("nan")
            if 1 < np.unique(labels[sample]).size < len(sample):
                silhouette = silhouette_score(scaled[sample], labels[sample])
            if 1 < np.unique(labels).size < n:
                davies_bouldin = davies_bouldin_score(scaled, labels)
                calinski_harabasz = calinski_harabasz_score(scaled, labels)
            rows.append(
                {
                    "k": k,
                    "inertia": model.kmeans.inertia_,
                    "silhouette": silhouette,
                    "davies_bouldin": davies_bouldin,
                    "calinski_harabasz": calinski_harabasz,
                    "ari_bootstrap": ari,
                    "min_share": min_share,
                    "median_run_h": median_run,
                    "passes": (
                        ari >= bootstrap["min"]
                        and min_share >= settings["min_share"]
                        and median_run >= settings["min_median_run_h"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def choose_k(table: pd.DataFrame, cfg: dict) -> int:
    """Choose the smallest passing K within tolerance of the best silhouette."""
    passing = table.loc[table["passes"]]
    if passing.empty:
        raise ValueError("No K passes the regime selection thresholds")
    cutoff = passing["silhouette"].max() - cfg["regimes"]["silhouette_tol"]
    eligible = passing.loc[passing["silhouette"].ge(cutoff), "k"]
    if eligible.empty:
        raise ValueError("No passing K has a defined silhouette")
    return int(eligible.min())


def name_regimes(centroids_original_units: pd.DataFrame, train_median_f2: float) -> list[str]:
    """Describe centroid direction, volatility and efficiency in original units."""
    counts: Counter[str] = Counter()
    names = []
    for centroid in centroids_original_units.itertuples(index=False):
        direction = "flat"
        if centroid.f1 > 0.02:
            direction = "up"
        elif centroid.f1 < -0.02:
            direction = "down"
        volatility = "volatile" if centroid.f2 > train_median_f2 else "calm"
        efficiency = "trending" if centroid.f4 >= 0.3 else "choppy"
        base = f"{volatility.capitalize()} {direction}, {efficiency}"
        counts[base] += 1
        names.append(f"{base} ({counts[base]})" if counts[base] > 1 else base)
    return names


def _mean_ci(
    returns: np.ndarray, in_regime: np.ndarray, block: int, n_resamples: int, seed: int, level: float
) -> np.ndarray:
    """Bootstrap a regime mean from aligned returns and membership on the hourly grid."""
    n = len(returns)
    if n < 2 * block:
        return np.full(2, np.nan)
    blocks_per_sample = (n + block - 1) // block
    offsets = np.arange(block)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_resamples):
        starts = rng.integers(n - block + 1, size=blocks_per_sample)
        indices = (starts[:, None] + offsets).ravel()[:n]
        members = indices[in_regime[indices]]
        if members.size:
            means.append(returns[members].mean())
    tail = (1 - level) / 2
    return np.quantile(means, [tail, 1 - tail]) if means else np.full(2, np.nan)


def per_regime_table(
    df: pd.DataFrame, w: pd.Series, regime: pd.Series, split: str, cfg: dict, cost_bps: float
) -> pd.DataFrame:
    """Attribute one symbol's in-split returns to the regimes known one bar earlier."""
    guard.check_split(split)
    in_split = df["split"].eq(split)
    simple_returns = backtest.bar_returns(df["close"]).loc[in_split]
    w = w.loc[in_split]
    net_returns = backtest.strategy_returns(w, simple_returns, backtest.cost_rate(cost_bps))
    bars = pd.DataFrame({"regime": regime.shift(1).loc[in_split], "w": w, "net": net_returns, "simple": simple_returns})
    attributed_hours = bars["regime"].count()
    hourly_returns = bars["net"].to_numpy()
    ci = cfg["regimes"]["ci"]

    rows = []
    for label, group in bars.groupby("regime", sort=True):
        returns = group["net"].to_numpy()
        exposed = group.loc[group["w"].ne(0), "net"]
        in_regime = bars["regime"].eq(label).to_numpy(dtype=bool, na_value=False)
        ci_low, ci_high = _mean_ci(hourly_returns, in_regime, **ci)
        rows.append(
            {
                "regime": label,
                "hours": len(group),
                "attributed_hours": attributed_hours,
                "exposure": group["w"].mean(),
                "mean_return": returns.mean(),
                "sharpe": backtest.sharpe(returns, cfg["project"]["hours_per_year"]),
                "hit_rate": exposed.gt(0).mean(),
                "bh_mean_return": group["simple"].mean(),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "cost_bps": cost_bps,
                "ci_level": ci["level"],
            }
        )
    return pd.DataFrame(rows, columns=list(_REGIME_METRICS)).astype(_REGIME_METRICS)


def _strategy_tables(
    klines: pd.DataFrame, labels: pd.Series, splits: list[str], names: list[str], cfg: dict
) -> pd.DataFrame:
    settings = cfg["backtest"]
    cost = settings["base_cost_bps"]
    path = _REPO_ROOT / cfg["results"]["dir"] / "selection.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection["selection_split"] != "val" or selection["cost_bps"] != cost:
        raise ValueError("selection.json must contain validation selections at the configured base cost")

    grid = {(pattern, patterns.params_id(params)): params for pattern, params in patterns.grid(cfg)}
    by_symbol = {symbol: bars for symbol, bars in klines.groupby("symbol", sort=False)}
    columns = ["pattern", "params_id", "symbol", "split", "regime", "name"]
    metrics = [metric for metric in _REGIME_METRICS if metric != "regime"]
    tables = []
    for winner in selection["selected"]:
        pattern, params_id, symbol = (winner[key] for key in ("pattern", "params_id", "symbol"))
        bars = by_symbol[symbol]
        params = grid[pattern, params_id]
        weights = backtest.positions(patterns.signal(bars, pattern, params, cfg))
        for split in splits:
            table = per_regime_table(bars, weights, labels.loc[bars.index], split, cfg, cost)
            if not table.empty:
                tables.append(table.assign(pattern=pattern, params_id=params_id, symbol=symbol, split=split))
    if not tables:
        types = dict.fromkeys(columns, "string") | _REGIME_METRICS
        return pd.DataFrame({column: pd.Series(dtype=types[column]) for column in columns + metrics})
    table = pd.concat(tables, ignore_index=True)
    table["name"] = table["regime"].map(dict(enumerate(names)))
    return table[columns + metrics].sort_values(columns[:-1], ignore_index=True)


def _plot_pca(path: Path, projected: np.ndarray, labels: np.ndarray, names: list[str]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 6), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots()
    for label, name in enumerate(names):
        points = projected[labels == label]
        axes.scatter(points[:, 0], points[:, 1], label=name, s=5, alpha=0.25, linewidths=0)
    axes.set(title="Training market regimes", xlabel="PC1", ylabel="PC2")
    axes.legend(markerscale=2)
    canvas.print_png(path)


def run_regimes(cfg: dict, splits: Iterable[str] | None = None) -> dict:
    """Fit train regimes and write the artifacts for the requested splits."""
    splits = guard.check_splits(cfg["backtest"]["splits"] if splits is None else splits)
    klines = guard.load_klines(cfg, splits)
    feature_frame = pd.concat([regime_features(bars, cfg) for _, bars in klines.groupby("symbol", sort=False)]).reindex(
        klines.index
    )
    labeled_features = klines[_BAR_KEYS].join(feature_frame)
    complete = np.isfinite(feature_frame).all(axis=1)
    train = labeled_features.loc[complete & klines["split"].eq("train")]
    k_table = k_selection_table(train, None, cfg)
    k = choose_k(k_table, cfg)
    model = fit_regime_model(train, k, cfg)

    labels = pd.Series(pd.NA, index=klines.index, dtype="Int64", name="regime")
    # Earlier history supplies the decision-time regime at split boundaries.
    for _, rows in labeled_features.loc[complete].groupby("split", sort=False):
        labels.loc[rows.index] = model.predict(rows)
    train_labels = labels.loc[train.index].to_numpy(dtype=int)
    centroids = pd.DataFrame(model.scaler.inverse_transform(model.kmeans.cluster_centers_), columns=_FEATURES)
    names = name_regimes(centroids, train["f2"].median())
    centroids = centroids.assign(
        k=np.arange(k), name=names, share_train=np.bincount(train_labels, minlength=k) / len(train)
    )

    pca = PCA(n_components=2, svd_solver="full")
    with threadpool_limits(limits=1):
        projected = pca.fit_transform(model.transform(train))
    loadings = pd.DataFrame(pca.components_, columns=_FEATURES).assign(component=["PC1", "PC2"])
    label_table = labeled_features.loc[klines["split"].isin(splits), _BAR_KEYS].assign(regime=labels)
    valid_labels = label_table.dropna(subset=["regime"])
    shares = []
    for split, rows in valid_labels.groupby("split", sort=False):
        counts = rows["regime"].value_counts()
        shares.extend(
            {"split": split, "regime": label, "name": name, "share": counts.get(label, 0) / len(rows)}
            for label, name in enumerate(names)
        )

    tables = {
        "k_selection": k_table,
        "centroids": centroids[["k", "name", *_FEATURES, "share_train"]],
        "pca_loadings": loadings[["component", *_FEATURES]],
        "regime_share": pd.DataFrame(shares, columns=["split", "regime", "name", "share"]),
        "per_regime": _strategy_tables(klines, labels, splits, names, cfg),
        "labels": label_table,
    }
    settings = cfg["regimes"]
    provenance = {"config_hash": config_hash(cfg), "git_commit": git_commit(), "seed": settings["random_state"]}
    metadata = {
        **provenance,
        "k": k,
        "n_train_rows": len(train),
        "names": names,
        "bounds": [bound.tolist() for bound in model.bounds],
        "scaler_mean": model.scaler.mean_.tolist(),
        "scaler_scale": model.scaler.scale_.tolist(),
        "centroids": centroids[_FEATURES].to_numpy().tolist(),
    }

    output = _REPO_ROOT / settings["dir"]
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: output / f"{name}.parquet" for name in tables}
    paths.update(pca=output / "pca.png", model=output / "model.json")
    with TemporaryDirectory(dir=output) as temp_dir:
        staged = Path(temp_dir)
        for name, frame in tables.items():
            table = pa.Table.from_pandas(frame, preserve_index=False)
            artifact_metadata = {f"tradelens.{key}": str(value) for key, value in provenance.items()}
            table = table.replace_schema_metadata({**table.schema.metadata, **artifact_metadata})
            pq.write_table(table, staged / paths[name].name)
        _plot_pca(staged / paths["pca"].name, projected, train_labels, names)
        results._write_json(staged / paths["model"].name, metadata)
        results._publish(staged, paths)
    return {"k": k, "dir": output}
