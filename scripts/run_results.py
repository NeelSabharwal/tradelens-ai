"""Write the configured results tables for the requested splits."""

import argparse
import sys

from tradelens import guard, results
from tradelens.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", help="Comma-separated split names (default: from config)")
    args = parser.parse_args()

    try:
        splits = None
        if args.splits is not None:
            splits = guard.check_splits(split.strip() for split in args.splits.split(","))
        cfg = load_config()
        paths = results.run_results(cfg, splits)
    except guard.SealedSplitError as exc:
        print(exc, file=sys.stderr)
        return 2

    split_names = ", ".join(splits or cfg["backtest"]["splits"])
    print(f"Wrote {len(paths)} artifacts for {split_names} to {paths['manifest'].parent}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
