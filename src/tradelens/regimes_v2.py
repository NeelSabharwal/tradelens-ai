"""Compare market regime clustering methods using training rows."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, pairwise_distances_argmin, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from tradelens import guard, regimes, results
from tradelens.config import _REPO_ROOT, config_hash, git_commit

_METHOD_COLUMNS = [
    "method",
    "n_clusters",
    "silhouette",
    "davies_bouldin",
    "ari_bootstrap",
    "min_share",
    "noise_share",
    "eligible",
]


def _scree(pca: PCA) -> pd.DataFrame:
    ratios = pca.explained_variance_ratio_
    return pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, len(ratios) + 1)],
            "explained_variance_ratio": ratios,
            "cumulative": ratios.cumsum(),
        }
    )


def _fit_pca(X: np.ndarray) -> PCA:
    with threadpool_limits(limits=1):
        return PCA(svd_solver="full").fit(X)


def scree_table(X: np.ndarray) -> pd.DataFrame:
    """Return the variance explained by each component of a full PCA."""
    return _scree(_fit_pca(X))


@dataclass(frozen=True)
class FittedMethod:
    n_fit: int
    labels_: np.ndarray
    centroids: np.ndarray
    _predict: Callable[[np.ndarray], np.ndarray] | None = None

    def assign(self, X: np.ndarray) -> np.ndarray:
        """Assign rows with the fitted predictor or by nearest centroid."""
        if not len(X):
            return np.empty(0, dtype=int)
        with threadpool_limits(limits=1):
            if self._predict is not None:
                return self._predict(X)
            return pairwise_distances_argmin(X, self.centroids)


def _sample_indices(n: int, size: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(n, min(size, n), replace=False)


def fit_method(name: str, X: np.ndarray, k: int, cfg: dict) -> FittedMethod:
    """Fit a clustering method on transformed training rows."""
    settings = cfg["regimes_v2"]
    seed = cfg["regimes"]["random_state"]
    with threadpool_limits(limits=1):
        if name == "kmeans":
            model = KMeans(n_clusters=k, n_init=cfg["regimes"]["n_init"], random_state=seed).fit(X)
            return FittedMethod(len(X), model.labels_, model.cluster_centers_, model.predict)
        if name == "gmm":
            model = GaussianMixture(n_components=k, covariance_type="full", random_state=seed, n_init=2).fit(X)
            return FittedMethod(len(X), model.predict(X), model.means_, model.predict)
        if name == "ward":
            clusterer = AgglomerativeClustering(n_clusters=k, linkage="ward")
        elif name == "hdbscan":
            clusterer = HDBSCAN(min_cluster_size=settings["hdbscan_min_cluster_size"])
        else:
            raise ValueError(f"Unknown regime clustering method: {name!r}")

        fitted_rows = np.asarray(X)[_sample_indices(len(X), settings["fit_sample"], seed)]
        labels = clusterer.fit_predict(fitted_rows)
        clusters = np.unique(labels[labels >= 0])
        if len(clusters) < 2:
            raise ValueError(f"{name} found fewer than two clusters")
        centroids = np.stack([fitted_rows[labels == label].mean(axis=0) for label in clusters])
        return FittedMethod(len(fitted_rows), labels, centroids)


def _cluster_scores(X: np.ndarray, labels: np.ndarray, sample: np.ndarray) -> dict:
    silhouette = davies_bouldin = np.nan
    sample_labels = labels[sample]
    with threadpool_limits(limits=1):
        if 1 < np.unique(sample_labels).size < len(sample):
            silhouette = silhouette_score(X[sample], sample_labels)
        if 1 < np.unique(labels).size < len(X):
            davies_bouldin = davies_bouldin_score(X, labels)
    return {"silhouette": silhouette, "davies_bouldin": davies_bouldin}


def _compare_method(name: str, X: np.ndarray, k: int, cfg: dict, sample: np.ndarray) -> dict:
    settings = cfg["regimes_v2"]
    model = fit_method(name, X, k, cfg)
    labels = model.assign(X)
    n_clusters = len(model.centroids)
    min_share = np.bincount(labels, minlength=n_clusters).min() / len(X)
    scores = _cluster_scores(X, labels, sample)

    bootstrap = settings["bootstrap"]
    rng = np.random.default_rng(bootstrap["seed"])
    ari_scores = []
    for _ in range(bootstrap["n"]):
        resample = X[rng.integers(len(X), size=len(X))]
        refit = fit_method(name, resample, k, cfg)
        ari_scores.append(adjusted_rand_score(labels, refit.assign(X)))
    ari = float(np.mean(ari_scores)) if ari_scores else np.nan
    return {
        "n_clusters": n_clusters,
        **scores,
        "ari_bootstrap": ari,
        "min_share": min_share,
        "noise_share": np.mean(model.labels_ < 0),
        "eligible": (ari >= settings["min_ari"] and min_share >= cfg["regimes"]["min_share"] and n_clusters >= 2),
    }


def compare_methods(X: np.ndarray, k: int, cfg: dict) -> pd.DataFrame:
    """Score each configured method on train and on seeded train resamples."""
    X = np.asarray(X)
    settings = cfg["regimes_v2"]
    sample = _sample_indices(len(X), settings["silhouette_sample"], cfg["regimes"]["random_state"])
    rows = []
    for name in settings["methods"]:
        try:
            scores = _compare_method(name, X, k, cfg, sample)
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError):
            scores = dict.fromkeys(_METHOD_COLUMNS[1:-1], np.nan) | {"eligible": False}
        rows.append({"method": name, **scores})
    return pd.DataFrame(rows, columns=_METHOD_COLUMNS)


def choose_method(table: pd.DataFrame, cfg: dict) -> str:
    """Pick the first eligible method within tolerance of the best silhouette."""
    eligible = table.loc[table["eligible"]]
    if eligible.empty:
        return "kmeans"
    cutoff = eligible["silhouette"].max() - cfg["regimes"]["silhouette_tol"]
    within_tolerance = eligible.loc[eligible["silhouette"].ge(cutoff), "method"]
    candidates = within_tolerance if not within_tolerance.empty else eligible["method"]
    return next(name for name in cfg["regimes_v2"]["methods"] if name in candidates.values)


def _plot_embedding(path: Path, X: np.ndarray, labels: np.ndarray, pca: PCA, settings: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from umap import UMAP

    seed = settings["seed"]
    sample = _sample_indices(len(X), settings["sample"], seed)
    with threadpool_limits(limits=1):
        points = pca.transform(X[sample])[:, :2]
        embedding = UMAP(
            n_components=2,
            n_neighbors=settings["n_neighbors"],
            min_dist=settings["min_dist"],
            random_state=seed,
            n_jobs=1,
        ).fit_transform(X[sample])

    figure = Figure(figsize=(12, 5), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    for axes, coordinates, title, prefix in ((left, points, "PCA", "PC"), (right, embedding, "UMAP", "UMAP ")):
        axes.scatter(coordinates[:, 0], coordinates[:, 1], c=labels[sample], s=5, alpha=0.4, linewidths=0)
        axes.set(title=title, xlabel=f"{prefix}1", ylabel=f"{prefix}2")
    canvas.print_png(path)


def _provenance(cfg: dict) -> dict:
    # Moving identical input and output files should preserve the artifact bytes.
    analytical_cfg = {
        **cfg,
        "data": {key: value for key, value in cfg["data"].items() if key != "processed_path"},
        "regimes_v2": {key: value for key, value in cfg["regimes_v2"].items() if key != "dir"},
    }
    return {
        "config_hash": config_hash(analytical_cfg),
        "git_commit": git_commit(),
        "seed": cfg["regimes"]["random_state"],
    }


def run_regimes_v2(cfg: dict, splits: Iterable[str] | None = None, k: int | None = None) -> dict:
    """Fit and select on train, then publish scores for the requested splits."""
    splits = guard.check_splits(splits or cfg["backtest"]["splits"])
    klines = guard.load_klines(cfg, splits)
    feature_frame = pd.concat(
        [regimes.regime_features(bars, cfg) for _, bars in klines.groupby("symbol", sort=False)]
    ).reindex(klines.index)
    complete = np.isfinite(feature_frame).all(axis=1)
    labeled_features = klines[regimes._BAR_KEYS].join(feature_frame).loc[complete]
    train = labeled_features.loc[labeled_features["split"].eq("train")]
    if k is None:
        k = regimes.choose_k(regimes.k_selection_table(train, None, cfg), cfg)
    transform = regimes.fit_regime_model(train, k, cfg).transform
    X_train = transform(train)
    methods = compare_methods(X_train, k, cfg)
    method = choose_method(methods, cfg)
    model = fit_method(method, X_train, k, cfg)
    pca = _fit_pca(X_train)
    scree = _scree(pca)
    loadings = pd.DataFrame(pca.components_, columns=regimes._FEATURES)
    loadings.insert(0, "component", scree["component"])

    settings = cfg["regimes_v2"]
    provenance = _provenance(cfg)
    split_scores = []
    for split in splits:
        rows = labeled_features.loc[labeled_features["split"].eq(split)]
        X = transform(rows) if len(rows) else X_train[:0]
        sample = _sample_indices(len(X), settings["silhouette_sample"], provenance["seed"])
        scores = _cluster_scores(X, model.assign(X), sample)
        split_scores.append({"split": split, "method": method, "n": len(X), **scores})
    tables = {
        "methods": methods,
        "scree": scree,
        "loadings": loadings,
        "split_scores": pd.DataFrame(split_scores),
    }
    method_records = methods.astype(object).where(methods.notna(), None).to_dict("records")
    metadata = {**provenance, "k": k, "method": method, "n_train_rows": len(train), "methods": method_records}
    output = _REPO_ROOT / settings["dir"]
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: output / f"{name}.parquet" for name in tables}
    umap = settings["umap"]
    if umap["enabled"]:
        paths["embedding"] = output / "embedding.png"
    paths["model"] = output / "model.json"
    with TemporaryDirectory(dir=output) as temp_dir:
        staged = Path(temp_dir)
        artifact_metadata = {f"tradelens.{key}": str(value) for key, value in provenance.items()}
        for name, frame in tables.items():
            table = pa.Table.from_pandas(frame, preserve_index=False)
            table = table.replace_schema_metadata({**table.schema.metadata, **artifact_metadata})
            pq.write_table(table, staged / paths[name].name)
        if umap["enabled"]:
            _plot_embedding(staged / paths["embedding"].name, X_train, model.assign(X_train), pca, umap)
        results._write_json(staged / paths["model"].name, metadata)
        results._publish(staged, paths)

    ari = next((row["ari_bootstrap"] for row in method_records if row["method"] == method), None)
    last_score = split_scores[-1]
    summary = {
        "method": method,
        "ari_bootstrap": ari,
        "silhouette": None if pd.isna(last_score["silhouette"]) else last_score["silhouette"],
        "split": last_score["split"],
    }
    return {"dir": output, "k": k, "summary": summary}
