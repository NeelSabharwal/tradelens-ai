"""Assemble the prepared TradeLens Space without installing the app or downloading models."""

import argparse
import re
import shutil
import sys
from pathlib import Path
from tempfile import gettempdir

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tradelens import guard  # noqa: E402
from tradelens.config import _REPO_ROOT, load_config  # noqa: E402


def build_space(cfg, out: Path) -> None:
    """Replace a Space staging folder below build/ or the system temp directory."""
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

    split = cfg["ask"]["card_split"]
    guard.check_split(split)
    cards = Path(cfg["cards"]["dir"])
    card_files = sorted((root / cards).glob(f"TL-RESULTS-*-{split.upper()}.md"))
    if not card_files:
        raise FileNotFoundError(f"No {split} results cards in {root / cards}")

    retrieval = cfg["retrieval"]
    results = Path(cfg["results"]["dir"])
    regimes = Path(cfg["regimes"]["dir"])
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
        cfg["intents"]["dataset"],
    ]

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

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for destination, source in sorted(files.items()):
        target = out / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "build" / "space")
    args = parser.parse_args()
    build_space(load_config(), args.out)
    print(f"Built Space in {args.out}")


if __name__ == "__main__":
    main()
