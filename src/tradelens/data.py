"""Download, verify, and normalise monthly Binance Vision klines."""

import csv
import fcntl
import hashlib
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from datetime import date
from io import BytesIO, TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from numpy.typing import ArrayLike, NDArray

from tradelens.config import config_hash, git_commit

HOUR_MS = 3_600_000
_MICROSECOND_THRESHOLD = 100_000_000_000_000
_MICROSECONDS_PER_MILLISECOND = 1_000
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]
PROCESSED_COLUMNS = ["symbol", *KLINE_COLUMNS[:-1], "missing", "split"]
_FLOAT_COLUMNS = ["open", "high", "low", "close", "volume", "quote_asset_volume", "taker_buy_base", "taker_buy_quote"]


class ChecksumError(Exception):
    """A downloaded archive does not match its checksum."""


def month_range(start: str, end: str) -> list[str]:
    """Return the inclusive sequence of YYYY-MM strings."""
    return pd.period_range(start, end, freq="M").astype(str).tolist()


def _kline_filename(symbol: str, interval: str, month: str) -> str:
    return f"{symbol}-{interval}-{month}.zip"


def kline_zip_path(raw_dir: str | Path, symbol: str, interval: str, month: str) -> Path:
    """Return the local path of a monthly archive."""
    return Path(raw_dir) / symbol / _kline_filename(symbol, interval, month)


def kline_url(base_url: str, symbol: str, interval: str, month: str) -> str:
    """Build the monthly archive URL directly."""
    return f"{base_url.rstrip('/')}/{symbol}/{interval}/{_kline_filename(symbol, interval, month)}"


def checksum_url(base_url: str, symbol: str, interval: str, month: str) -> str:
    """Build the monthly checksum URL directly."""
    return f"{kline_url(base_url, symbol, interval, month)}.CHECKSUM"


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading it into memory."""
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_checksum(path: str | Path) -> str:
    """Read the first token of a Binance Vision checksum file."""
    try:
        tokens = Path(path).read_text(encoding="ascii").split(maxsplit=1)
    except UnicodeError as exc:
        raise ChecksumError(f"Invalid checksum file {path}") from exc
    if not tokens:
        raise ChecksumError(f"Empty checksum file {path}")
    return tokens[0]


def verify_checksum(zip_path: str | Path, checksum_path: str | Path) -> None:
    """Raise if an archive's SHA-256 differs from its published digest."""
    expected = read_checksum(checksum_path)
    _check_digest(zip_path, expected, sha256_file(zip_path))


def _check_digest(zip_path: str | Path, expected: str, actual: str) -> None:
    if actual != expected.lower():
        raise ChecksumError(f"SHA-256 mismatch for {zip_path}: expected {expected}, got {actual}")


def _download_file(
    session: requests.Session, url: str, path: Path, settings: dict, sleep: Callable[[float], None]
) -> None:
    retries = settings["retries"]
    for attempt in range(retries + 1):
        try:
            response = session.get(url, timeout=settings["timeout_s"])
            response.raise_for_status()
            path.write_bytes(response.content)
            return
        except Exception:
            if attempt == retries:
                raise
            sleep(settings["backoff_s"] * 2**attempt)


@contextmanager
def _lock_directory(directory: Path) -> Iterator[None]:
    # Keep cache validation and publication of both files under the same lock.
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def download_month(
    symbol: str,
    month: str,
    data_cfg: dict,
    raw_dir: str | Path,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Reuse a verified archive or download and verify a new pair."""
    interval = data_cfg["interval"]
    zip_path = kline_zip_path(raw_dir, symbol, interval, month)
    checksum_path = zip_path.with_suffix(".zip.CHECKSUM")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with _lock_directory(zip_path.parent):
        try:
            verify_checksum(zip_path, checksum_path)
        except (ChecksumError, FileNotFoundError):
            zip_path.unlink(missing_ok=True)
            checksum_path.unlink(missing_ok=True)
        else:
            return zip_path

        settings = data_cfg["download"]
        base_url = data_cfg["base_url"]
        client_context = requests.Session() if session is None else nullcontext(session)
        with client_context as client, TemporaryDirectory(dir=zip_path.parent) as temp_dir:
            if session is None:
                client.headers["User-Agent"] = settings["user_agent"]
            staged_zip = Path(temp_dir) / zip_path.name
            staged_checksum = Path(temp_dir) / checksum_path.name
            _download_file(client, checksum_url(base_url, symbol, interval, month), staged_checksum, settings, sleep)
            _download_file(client, kline_url(base_url, symbol, interval, month), staged_zip, settings, sleep)
            verify_checksum(staged_zip, staged_checksum)
            staged_checksum.replace(checksum_path)
            try:
                staged_zip.replace(zip_path)
            except OSError:
                checksum_path.unlink(missing_ok=True)
                raise
    return zip_path


def download_all(cfg: dict, session: requests.Session | None = None) -> list[Path]:
    """Fetch each configured symbol and month in config order."""
    data_cfg = cfg["data"]
    months = month_range(data_cfg["start_month"], data_cfg["end_month"])
    return [
        download_month(symbol, month, data_cfg, data_cfg["raw_dir"], session)
        for symbol in data_cfg["symbols"]
        for month in months
    ]


def normalise_time_ms(values: ArrayLike) -> NDArray[np.int64]:
    """Convert mixed microsecond and millisecond timestamps to int64 milliseconds."""
    timestamps = np.asarray(values, dtype=np.int64)
    return np.where(timestamps >= _MICROSECOND_THRESHOLD, timestamps // _MICROSECONDS_PER_MILLISECOND, timestamps)


def rows_to_frame(rows: Iterable[Sequence[str | int | float]], symbol: str) -> pd.DataFrame:
    """Convert CSV rows to typed klines and drop Binance's ignore field."""
    frame = pd.DataFrame(rows, columns=KLINE_COLUMNS).drop(columns="ignore")
    frame = frame.astype(dict.fromkeys(_FLOAT_COLUMNS, "float64") | {"number_of_trades": "int64"})
    for column in ("open_time", "close_time"):
        frame[column] = normalise_time_ms(frame[column])
    frame["symbol"] = symbol
    frame.attrs["symbol"] = symbol
    return frame


def read_kline_zip(path: str | Path, symbol: str) -> pd.DataFrame:
    """Read the single CSV in a monthly archive, allowing an optional header."""
    with ZipFile(path) as archive:
        return _read_kline_archive(archive, path, symbol)


def read_verified_kline_zip(zip_path: str | Path, checksum_path: str | Path, symbol: str) -> pd.DataFrame:
    """Verify and parse the same snapshot of a monthly archive."""
    expected = read_checksum(checksum_path)
    content = Path(zip_path).read_bytes()
    _check_digest(zip_path, expected, hashlib.sha256(content).hexdigest())
    with BytesIO(content) as buffer, ZipFile(buffer) as archive:
        return _read_kline_archive(archive, zip_path, symbol)


def _read_kline_archive(archive: ZipFile, path: str | Path, symbol: str) -> pd.DataFrame:
    csv_files = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    if len(csv_files) != 1:
        raise ValueError(f"Expected one CSV in {path}, found {len(csv_files)}")
    with archive.open(csv_files[0]) as member, TextIOWrapper(member, encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.reader(file) if row]
    if rows and rows[0][0].strip().lower().replace("_", "").replace(" ", "") == "opentime":
        rows.pop(0)
    return rows_to_frame(rows, symbol)


def reindex_hourly(df: pd.DataFrame, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Insert missing hourly rows, keeping the first kline for each open time."""
    symbol = df["symbol"].iat[0] if not df.empty else df.attrs.get("symbol")
    source = df.drop_duplicates("open_time").set_index("open_time")
    source = source.astype({"number_of_trades": "Int64", "close_time": "Int64"})
    hours = pd.Index(range(start_ms, end_ms + 1, HOUR_MS), dtype="int64", name="open_time")
    missing = ~hours.isin(source.index)
    hourly = source.reindex(hours)
    hourly["symbol"] = symbol
    hourly["missing"] = missing
    hourly.loc[missing, "close_time"] = hours[missing] + HOUR_MS - 1
    hourly["close_time"] = hourly["close_time"].astype("int64")
    return hourly.reset_index()


def _split_day(value: str | date) -> pd.Timestamp:
    timestamp = pd.to_datetime(value, utc=True)
    if pd.isna(timestamp):
        raise ValueError(f"Invalid split date: {value!r}")
    return timestamp.normalize()


def validate_splits(splits: dict) -> None:
    """Require increasing, disjoint ranges of inclusive UTC dates in mapping order."""
    previous_end = None
    for name, bounds in splits.items():
        start = _split_day(bounds["start"])
        end = _split_day(bounds["end"])
        if end < start:
            raise ValueError(f"Split {name!r} ends before it starts")
        if previous_end is not None and start <= previous_end:
            raise ValueError(f"Split {name!r} must start after the previous split ends")
        previous_end = end


def assign_split(open_time_ms: pd.Series, splits: dict) -> pd.Series:
    """Label each open time using the configured inclusive UTC dates."""
    validate_splits(splits)
    times = pd.to_datetime(open_time_ms, unit="ms", utc=True)
    labels = pd.Series(index=open_time_ms.index, dtype="string")
    for name, bounds in splits.items():
        start = _split_day(bounds["start"])
        stop = _split_day(bounds["end"]) + pd.Timedelta(days=1)
        labels.loc[(times >= start) & (times < stop)] = name
    if labels.isna().any():
        unassigned = open_time_ms.loc[labels.isna()].iloc[0]
        raise ValueError(f"No split contains open_time {unassigned} ms UTC")
    return labels


def build_klines(raw_frames: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """Build a shared, sorted hourly grid with split labels for all symbols."""
    data_cfg = cfg["data"]
    start = pd.Period(data_cfg["start_month"], freq="M").start_time
    stop = (pd.Period(data_cfg["end_month"], freq="M") + 1).start_time
    start_ms = int(start.as_unit("ms").asm8.astype("int64"))
    end_ms = int(stop.as_unit("ms").asm8.astype("int64")) - HOUR_MS
    frames = [
        reindex_hourly(raw_frames[symbol], start_ms, end_ms).assign(symbol=symbol)
        for symbol in sorted(data_cfg["symbols"])
    ]
    processed = pd.concat(frames, ignore_index=True)
    processed["split"] = assign_split(processed["open_time"], cfg["splits"])
    return processed[PROCESSED_COLUMNS]


def write_parquet(df: pd.DataFrame, path: str | Path, cfg: dict) -> None:
    """Write the dataset with its configuration hash and Git commit."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"tradelens.config_hash"] = config_hash(cfg).encode()
    metadata[b"tradelens.git_commit"] = git_commit().encode()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        staged = Path(temp_dir) / output.name
        pq.write_table(table.replace_schema_metadata(metadata), staged)
        staged.replace(output)
