"""Verify local monthly archives and build the hourly dataset and report."""

import sys
from pathlib import Path

import pandas as pd

from tradelens.config import load_config
from tradelens.data import (
    ChecksumError,
    build_klines,
    kline_zip_path,
    month_range,
    read_verified_kline_zip,
    write_parquet,
)
from tradelens.quality import failures, render_report, run_quality_checks


def main() -> int:
    cfg = load_config()
    data_cfg = cfg["data"]
    months = month_range(data_cfg["start_month"], data_cfg["end_month"])
    raw_frames = {}
    verified = 0
    try:
        for symbol in data_cfg["symbols"]:
            monthly_frames = []
            for month in months:
                path = kline_zip_path(data_cfg["raw_dir"], symbol, data_cfg["interval"], month)
                monthly_frames.append(read_verified_kline_zip(path, path.with_suffix(".zip.CHECKSUM"), symbol))
                verified += 1
            raw_frames[symbol] = pd.concat(monthly_frames, ignore_index=True)
    except (ChecksumError, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1

    processed = build_klines(raw_frames, cfg)
    results = run_quality_checks(raw_frames, processed, cfg, checksums_verified=verified)
    failed = failures(results, cfg["quality"]["exceptions"])
    if not failed:
        write_parquet(processed, data_cfg["processed_path"], cfg)
    report_path = Path(data_cfg["quality_report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(results, cfg), encoding="utf-8")
    if failed:
        print(f"The dataset was not updated. {len(failed)} failed checks. Report: {report_path}")
        return 1
    print(
        f"Built {len(processed)} rows from {verified} archives with {len(failed)} failed checks. Report: {report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
