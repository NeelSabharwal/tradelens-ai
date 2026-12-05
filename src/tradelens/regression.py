"""Fit historical volatility and direction models on authorized hourly bars."""

from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from tradelens import features, guard, regimes, results
from tradelens.config import _REPO_ROOT, config_hash, git_commit
from tradelens.data import HOUR_MS

_BAR_KEYS = ["symbol", "open_time", "split"]
_VOL_COLUMNS = ["symbol", "split", "model", "n", "rmse", "mae", "r2"]
_DIRECTION_COLUMNS = ["symbol", "split", "model", "n", "auc", "auc_lo", "auc_hi", "base_rate", "C"]
_PARQUET_TYPES = dict.fromkeys(("symbol", "split", "model", "feature"), pa.string()) | {"n": pa.int64()}


def _hourly_returns(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"].astype(float)
    close = close.where(np.isfinite(close) & close.gt(0) & ~bars["missing"].fillna(True))
    return features.log_returns(close).where(bars["open_time"].diff().eq(HOUR_MS))


def _log_realised_vol(returns: pd.Series, horizon: int) -> pd.Series:
    with np.errstate(divide="ignore"):
        return np.log(np.sqrt(returns.pow(2).rolling(horizon).sum()))


def _feature_frame(bars: pd.DataFrame, returns: pd.Series, log_vol: pd.Series, cfg: dict) -> pd.DataFrame:
    frame = regimes.regime_features(bars, cfg).assign(r1=returns, abs_r1=returns.abs(), persistence=log_vol)
    return frame[[*cfg["regression"]["features"], "persistence"]]


def regression_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return trailing features for one symbol in the input's bar order."""
    returns = _hourly_returns(df)
    log_vol = _log_realised_vol(returns, cfg["regression"]["horizon_h"])
    return _feature_frame(df, returns, log_vol, cfg)


def regression_frame(klines: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep complete features and targets whose future bars stay in the same split."""
    horizon = cfg["regression"]["horizon_h"]
    columns = [*_BAR_KEYS, *cfg["regression"]["features"], "persistence", "y_vol", "y_dir"]
    frames = []
    klines = klines.sort_values(["symbol", "open_time"], ignore_index=True)
    for _, bars in klines.groupby("symbol", sort=True, observed=True):
        returns = _hourly_returns(bars)
        log_vol = _log_realised_vol(returns, horizon)
        values = _feature_frame(bars, returns, log_vol, cfg)
        values["y_vol"] = log_vol.shift(-horizon)
        values["y_dir"] = returns.shift(-1).gt(0).astype(int)

        # Each successive pair from t through t+h must share a split.
        split = bars["split"]
        same_split = split.eq(split.shift()).fillna(False)
        complete_target = same_split.rolling(horizon).sum().shift(-horizon).eq(horizon)
        valid = (
            complete_target
            & split.isin(("train", "val", "test"))
            & np.isfinite(bars["open_time"])
            & np.isfinite(values).all(axis=1)
        )
        frames.append(pd.concat([bars[_BAR_KEYS], values], axis=1).loc[valid, columns])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def fit_vol_models(frame: pd.DataFrame, cfg: dict) -> dict:
    """Fit on train and select ridge and lasso penalties by validation RMSE."""
    settings = cfg["regression"]
    columns = settings["features"]
    seed = settings["bootstrap"]["seed"]
    estimators = {"ols": LinearRegression, "ridge": Ridge, "lasso": Lasso}
    fits = {}
    for symbol, rows in frame.groupby("symbol", sort=True, observed=True):
        train = rows.loc[rows["split"].eq("train")]
        val = rows.loc[rows["split"].eq("val")]
        if train.empty:
            continue
        for model in settings["vol_models"]:
            alphas = [None] if model == "ols" else [float(alpha) for alpha in settings["alphas"]]
            best_rmse = np.inf
            for alpha in alphas:
                params = {} if alpha is None else {"alpha": alpha}
                if model == "lasso":
                    params["random_state"] = seed
                pipeline = make_pipeline(StandardScaler(), estimators[model](**params))
                pipeline.fit(train[columns], train["y_vol"])
                if model == "ols" or val.empty:
                    fits[symbol, model] = {"pipeline": pipeline, "alpha": alpha}
                    break
                rmse = mean_squared_error(val["y_vol"], pipeline.predict(val[columns])) ** 0.5
                if rmse < best_rmse:
                    best_rmse = rmse
                    fits[symbol, model] = {"pipeline": pipeline, "alpha": alpha}
    return fits


def vol_table(frame: pd.DataFrame, fits: dict, cfg: dict, splits: Iterable[str]) -> pd.DataFrame:
    """Score the volatility fits and the persistence baseline on requested splits."""
    columns = cfg["regression"]["features"]
    splits = tuple(splits)
    records = []
    for symbol, rows in frame.groupby("symbol", sort=True, observed=True):
        for split in splits:
            data = rows.loc[rows["split"].eq(split)]
            if data.empty:
                continue
            fitted_values = {"persistence": data["persistence"]}
            for model in cfg["regression"]["vol_models"]:
                if (fit := fits.get((symbol, model))) is not None:
                    fitted_values[model] = fit["pipeline"].predict(data[columns])
            y = data["y_vol"]
            for model, fitted in fitted_values.items():
                records.append(
                    {
                        "symbol": symbol,
                        "split": split,
                        "model": model,
                        "n": len(data),
                        "rmse": mean_squared_error(y, fitted) ** 0.5,
                        "mae": mean_absolute_error(y, fitted),
                        "r2": r2_score(y, fitted) if len(data) > 1 else np.nan,
                    }
                )
    return pd.DataFrame(records, columns=_VOL_COLUMNS)


def fit_direction(frame: pd.DataFrame, cfg: dict) -> dict:
    """Fit logistic models on train and choose C by validation ROC AUC."""
    settings = cfg["regression"]
    columns = settings["features"]
    fits = {}
    for symbol, rows in frame.groupby("symbol", sort=True, observed=True):
        train = rows.loc[rows["split"].eq("train")]
        val = rows.loc[rows["split"].eq("val")]
        if train["y_dir"].nunique() < 2:
            continue
        best_auc = -np.inf
        for penalty in settings["direction_C"]:
            c = float(penalty)
            pipeline = make_pipeline(
                StandardScaler(), LogisticRegression(C=c, random_state=settings["bootstrap"]["seed"])
            )
            pipeline.fit(train[columns], train["y_dir"])
            if val["y_dir"].nunique() < 2:
                fits[symbol] = {"pipeline": pipeline, "C": c}
                break
            auc = roc_auc_score(val["y_dir"], pipeline.predict_proba(val[columns])[:, 1])
            if auc > best_auc:
                best_auc = auc
                fits[symbol] = {"pipeline": pipeline, "C": c}
    return fits


def block_bootstrap_auc(y, score, block_h: int, n: int, seed: int) -> tuple[float, float, float]:
    """Return ROC AUC and a percentile interval from contiguous resampled blocks."""
    y = np.asarray(y)
    score = np.asarray(score)
    if block_h < 1:
        raise ValueError("block_h must be positive")
    if np.unique(y).size < 2:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y, score)
    # A shorter sample has only one block, the sample itself.
    block_h = min(block_h, len(y))
    offsets = np.arange(block_h)
    blocks_per_sample = (len(y) + block_h - 1) // block_h
    rng = np.random.default_rng(seed)
    resampled = []
    for _ in range(n):
        starts = rng.integers(0, len(y) - block_h + 1, size=blocks_per_sample)
        indices = (starts[:, None] + offsets).ravel()[: len(y)]
        labels = y[indices]
        if labels.min() != labels.max():
            resampled.append(roc_auc_score(labels, score[indices]))
    lo, hi = np.percentile(resampled, [2.5, 97.5]) if resampled else (np.nan, np.nan)
    return float(auc), float(lo), float(hi)


def direction_table(frame: pd.DataFrame, fits: dict, cfg: dict, splits: Iterable[str]) -> pd.DataFrame:
    """Score direction fits in chronological order within each requested split."""
    settings = cfg["regression"]
    splits = tuple(splits)
    records = []
    for symbol, rows in frame.groupby("symbol", sort=True, observed=True):
        if (fit := fits.get(symbol)) is None:
            continue
        for split in splits:
            data = rows.loc[rows["split"].eq(split)].sort_values("open_time", kind="stable")
            if data.empty:
                continue
            y = data["y_dir"]
            score = fit["pipeline"].predict_proba(data[settings["features"]])[:, 1]
            auc, lo, hi = block_bootstrap_auc(y, score, **settings["bootstrap"])
            records.append(
                {
                    "symbol": symbol,
                    "split": split,
                    "model": "logistic",
                    "n": len(data),
                    "auc": auc,
                    "auc_lo": lo,
                    "auc_hi": hi,
                    "base_rate": y.mean(),
                    "C": fit["C"],
                }
            )
    return pd.DataFrame(records, columns=_DIRECTION_COLUMNS)


def _coefficients(vol_fits: dict, direction_fits: dict, columns: list[str]) -> pd.DataFrame:
    records = []
    fitted = {**vol_fits, **{(symbol, "logistic"): fit for symbol, fit in direction_fits.items()}}
    for (symbol, model), fit in sorted(fitted.items()):
        coefficients = fit["pipeline"][-1].coef_.ravel()
        penalty = fit["C"] if model == "logistic" else fit["alpha"]
        records.extend(
            (symbol, model, feature, coef, penalty) for feature, coef in zip(columns, coefficients, strict=True)
        )
    return pd.DataFrame(records, columns=["symbol", "model", "feature", "coef", "penalty"])


def _summary(vol: pd.DataFrame, direction: pd.DataFrame, symbols: Iterable[str], split: str) -> dict:
    rmses = vol.loc[vol["split"].eq(split)].set_index(["symbol", "model"])["rmse"]
    aucs = direction.loc[direction["split"].eq(split)].set_index("symbol")
    summary = {}
    for symbol in symbols:
        scores = aucs.loc[symbol] if symbol in aucs.index else {}
        metrics = {
            "ridge_rmse": rmses.get((symbol, "ridge")),
            "persistence_rmse": rmses.get((symbol, "persistence")),
            **{name: scores.get(name) for name in ("auc", "auc_lo", "auc_hi")},
        }
        summary[symbol] = {
            "split": split,
            **{key: float(value) if pd.notna(value) else None for key, value in metrics.items()},
        }
    return summary


def run_regression(cfg: dict, splits: Iterable[str] | None = None) -> dict:
    """Fit on historical bars and publish artifacts for the requested splits."""
    settings = cfg["regression"]
    splits = guard.check_splits(splits or settings["splits"])
    klines = guard.load_klines(cfg, splits)
    frame = regression_frame(klines, cfg)
    fitting = frame.loc[frame["split"].isin(("train", "val"))]
    with threadpool_limits(limits=1):
        vol_fits = fit_vol_models(fitting, cfg)
        direction_fits = fit_direction(fitting, cfg)
        vol = vol_table(frame, vol_fits, cfg, splits)
        direction = direction_table(frame, direction_fits, cfg, splits)
    coefficients = _coefficients(vol_fits, direction_fits, settings["features"])

    alphas = {}
    for (symbol, model), fit in vol_fits.items():
        alphas.setdefault(symbol, {})[model] = fit["alpha"]
    metadata = {
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "seed": settings["bootstrap"]["seed"],
        "splits": splits,
        "alphas": alphas,
        "C": {symbol: fit["C"] for symbol, fit in direction_fits.items()},
        "n_rows": {split: int(frame["split"].eq(split).sum()) for split in ("train", "val", *splits)},
    }
    output = _REPO_ROOT / settings["dir"]
    output.mkdir(parents=True, exist_ok=True)
    tables = {"vol": vol, "direction": direction, "coefficients": coefficients}
    paths = {name: output / f"{name}.parquet" for name in tables}
    paths["model"] = output / "model.json"
    with TemporaryDirectory(dir=output) as temp_dir:
        staged = Path(temp_dir)
        for name, table in tables.items():
            schema = pa.schema([(column, _PARQUET_TYPES.get(column, pa.float64())) for column in table.columns])
            pq.write_table(pa.Table.from_pandas(table, schema=schema, preserve_index=False), staged / paths[name].name)
        results._write_json(staged / paths["model"].name, metadata)
        results._publish(staged, paths)

    symbols = sorted(set(klines["symbol"].dropna()) | set(cfg["data"].get("symbols", ())))
    return {"dir": output, "summary": _summary(vol, direction, symbols, splits[-1])}
