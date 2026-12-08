"""Assemble the prepared TradeLens Space without installing the app or downloading models."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tradelens import guard, spelling  # noqa: E402
from tradelens.config import _REPO_ROOT, DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from tradelens.data import sha256_file  # noqa: E402

_SPACE_MARKER = ".tradelens-space"


def check_no_sealed_rows(path: Path, cfg) -> None:
    """Reject Parquet rows with sealed split labels, timestamps, or identifiers."""
    if guard.is_frozen():
        return

    test_start = pd.to_datetime(cfg["splits"]["test"]["start"], utc=True)
    test_start_ms = int(test_start.as_unit("ms").asm8.astype("int64"))
    frame = pq.read_table(path).to_pandas(ignore_metadata=True)
    for name, values in frame.items():
        if name == "split" and values.eq("test").any():
            raise ValueError(f"{path} contains sealed split labels")
        if pd.api.types.is_datetime64_any_dtype(values.dtype) and pd.to_datetime(values, utc=True).ge(test_start).any():
            raise ValueError(f"{path} contains sealed timestamps in {name}")
        if name == "open_time" and pd.api.types.is_numeric_dtype(values.dtype) and values.ge(test_start_ms).any():
            raise ValueError(f"{path} contains sealed timestamps in {name}")
        if name in {"doc_id", "chunk_id"} and values.astype("string[python]").str.contains(r"-TEST\b", na=False).any():
            raise ValueError(f"{path} contains sealed identifiers in {name}")


def _check_replaceable_output(out: Path) -> None:
    if out.is_symlink():
        raise ValueError(f"Refusing to replace symlink: {out}")
    if out.exists():
        marker = out / _SPACE_MARKER
        marked = marker.is_file() and not marker.is_symlink()
        if not out.is_dir() or (not marked and any(out.iterdir())):
            raise ValueError(f"Refusing to replace unrelated Space output: {out}")


def build_space(cfg, out: Path) -> None:
    """Replace a Space staging folder below build/ or the system temp directory."""
    if cfg != load_config(DEFAULT_CONFIG_PATH):
        raise ValueError("Space build requires the shipped config")

    root = _REPO_ROOT
    build_dir = root / "build"
    temp_dir = Path(gettempdir()).resolve()
    if out.is_symlink():
        raise ValueError(f"Refusing to replace symlink: {out}")
    out = out.resolve()
    under_build = build_dir in out.parents
    under_temp = temp_dir in out.parents and not out.is_relative_to(root) and out not in root.parents
    if not (under_build or under_temp):
        raise ValueError(f"Space output must be below {build_dir} or {temp_dir}: {out}")
    _check_replaceable_output(out)

    split = cfg["ask"]["card_split"]
    guard.check_split(split)
    cards = Path(cfg["cards"]["dir"])
    card_files = sorted((root / cards).glob(f"TL-RESULTS-*-{split.upper()}.md"))
    if not card_files:
        raise FileNotFoundError(f"No {split} results cards in {root / cards}")

    retrieval = cfg["retrieval"]
    results = Path(cfg["results"]["dir"])
    regimes = Path(cfg["regimes"]["dir"])
    dataset = Path(cfg["intents"]["dataset"])
    licences = root / "data/corpus/LICENSES"
    prepared = [
        retrieval["chunks_path"],
        retrieval["index_path"],
        f"{retrieval['index_path']}.sha256",
        cards / "index.json",
        *(path.relative_to(root) for path in card_files),
        *(
            results / name
            for name in ("backtests.parquet", "baselines.parquet", "random_timing.parquet", "selection.json")
        ),
        *(regimes / name for name in ("per_regime.parquet", "regime_share.parquet", "centroids.parquet", "pca.png")),
        cfg.get("app", {}).get("equity_path", "artifacts/app/equity.parquet"),
        cfg["corpus"]["manifest"],
        "data/processed/DATA_LICENSE.md",
        *(path.relative_to(root) for path in licences.rglob("*") if path.is_file()),
        dataset,
    ]
    tool_data = cfg["tool"]["data_path"]
    if (root / tool_data).exists():
        prepared.append(tool_data)
    words_path = cfg.get("spelling", {}).get("words_path")
    if words_path and (root / words_path).is_file():
        prepared.append(words_path)

    files = {Path(name): root / "app" / name for name in ("app.py", "requirements.txt", "README.md")}
    files.update({Path("tradelens", path.name): path for path in (root / "src" / "tradelens").glob("*.py")})
    for path in map(Path, ["configs/config.yaml", *prepared]):
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Expected a repository-relative Space artifact path: {path}")
        if (
            path.parts[0] in {"models", "eval", ".git"}
            or path.is_relative_to("data/raw")
            or path == Path("data/processed/klines_1h.parquet")
            or path.suffix in {".zip", ".pyc"}
            or "__pycache__" in path.parts
            or re.search(r"_test\b|hard\.csv", path.as_posix())
        ):
            raise ValueError(f"Excluded Space artifact: {path}")
        if re.search(r"-TEST\b", path.as_posix()):
            guard.check_split("test")
        files[path] = root / path

    for source in files.values():
        if source.resolve() != source or source.is_relative_to(out):
            raise ValueError(f"Invalid Space input: {source}")
        if not source.is_file():
            raise FileNotFoundError(source)

    dataset_source = files.pop(dataset)
    for source in files.values():
        if source.suffix == ".parquet":
            check_no_sealed_rows(source, cfg)
    dataset_digest = sha256_file(dataset_source)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "space"
        for destination, source in sorted(files.items()):
            target = staged / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

        if cfg.get("spelling", {}).get("enabled"):  # spelling vocabulary: train rows only, never val/test texts
            counts_path = staged / spelling.TRAIN_COUNTS_PATH
            counts_path.parent.mkdir(parents=True, exist_ok=True)
            counts = spelling.train_word_counts(dataset_source)
            counts_path.write_text(json.dumps(dict(sorted(counts.items()))) + "\n", encoding="utf-8")

        digest_path = staged / f"{dataset}.sha256"
        digest_path.parent.mkdir(parents=True, exist_ok=True)
        digest_path.write_text(f"{dataset_digest}\n", encoding="ascii")
        (staged / _SPACE_MARKER).write_text("TradeLens Space\n", encoding="ascii")

        _check_replaceable_output(out)
        if out.exists():
            shutil.rmtree(out)
        staged.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "build" / "space")
    args = parser.parse_args()
    build_space(load_config(), args.out)
    print(f"Built Space in {args.out}")


if __name__ == "__main__":
    main()
