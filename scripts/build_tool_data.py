"""Prepare hourly bars for the live backtest tool."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tradelens import guard
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config
from tradelens.tool import _end_ms


def main() -> None:
    cfg = load_config()
    settings = cfg["tool"]
    path = _REPO_ROOT / settings["data_path"]
    end = _end_ms(settings["max_end"])
    columns = ["symbol", "open_time", "open", "high", "low", "close", "missing", "split"]
    klines = guard.load_klines(cfg, ["warmup", "train", "val"])
    bars = klines.loc[klines["open_time"].le(end), columns]
    provenance = {
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "row_counts": {
            "total": len(bars),
            "by_split": {split: int(count) for split, count in bars["split"].value_counts().items()},
            "by_symbol": {symbol: int(count) for symbol, count in bars["symbol"].value_counts().items()},
        },
    }

    provenance_path = path.with_suffix(".provenance.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged_bars = Path(directory) / path.name
        staged_provenance = Path(directory) / provenance_path.name
        bars.to_parquet(staged_bars, index=False)
        staged_provenance.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staged_bars.replace(path)
        staged_provenance.replace(provenance_path)


if __name__ == "__main__":
    main()
