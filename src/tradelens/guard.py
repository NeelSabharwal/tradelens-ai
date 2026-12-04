"""Guard access to sealed splits and evaluation resources."""

import os
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from tradelens.config import _REPO_ROOT
from tradelens.data import HOUR_MS, _split_day, assign_split

SEALED_SPLITS = frozenset({"test"})
KNOWN_SPLITS = ("warmup", "train", "val", "test")


class SealedSplitError(RuntimeError):
    """A sealed resource was requested before the freeze."""


def is_frozen() -> bool:
    """Return whether the freeze is enabled."""
    return os.environ.get("FREEZE") == "1"


def check_split(split: str) -> None:
    """Validate a split name and check access."""
    if split not in KNOWN_SPLITS:
        raise ValueError(f"Unknown split: {split!r}")
    if split in SEALED_SPLITS:
        require_frozen(f"Split {split!r}")


def check_splits(splits: Iterable[str]) -> list[str]:
    """Validate each requested split and return them in order."""
    checked = []
    for split in splits:
        check_split(split)
        checked.append(split)
    return checked


def require_frozen(resource: str) -> None:
    """Require the freeze before accessing a sealed resource."""
    if not is_frozen():
        raise SealedSplitError(
            f'{resource} is sealed. Set FREEZE=1 after the owner answers "freeze" in coord/QUESTIONS.md.'
        )


def split_end_ms(cfg: dict, split: str) -> int:
    """Return the last hourly open time of the split in UTC milliseconds."""
    next_day = _split_day(cfg["splits"][split]["end"]) + pd.Timedelta(days=1)
    return int(next_day.as_unit("ms").asm8.astype("int64")) - HOUR_MS


def load_klines(cfg: dict, splits: Iterable[str], path: str | Path | None = None) -> pd.DataFrame:
    """Load sorted kline history through the latest requested split."""
    checked = check_splits(splits)
    end_ms = max(split_end_ms(cfg, split) for split in checked)
    parquet_path = _REPO_ROOT / (cfg["data"]["processed_path"] if path is None else path)
    frame = pd.read_parquet(parquet_path, engine="pyarrow", filters=[("open_time", "<=", end_ms)])
    expected_splits = assign_split(frame["open_time"], cfg["splits"])
    if "split" not in frame or not frame["split"].eq(expected_splits).fillna(False).all():
        raise ValueError("Kline split labels must match open_time dates")
    return frame.sort_values(["symbol", "open_time"], ignore_index=True)
