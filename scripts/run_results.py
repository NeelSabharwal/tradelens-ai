"""Write results tables. For the test split, use scripts/run_test_eval.py quant."""

import argparse
import sys

from tradelens import guard, results
from tradelens.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", help="Comma-separated split names (default: from config)")
    args = parser.parse_args()

    try:
        cfg = load_config()
        splits = cfg["backtest"]["splits"] if args.splits is None else [s.strip() for s in args.splits.split(",")]
        if "test" in splits:
            raise guard.SealedSplitError("Use scripts/run_test_eval.py quant for the test split after FREEZE=1.")
        splits = guard.check_splits(splits)
        paths = results.run_results(cfg, splits)
    except guard.SealedSplitError as exc:
        print(exc, file=sys.stderr)
        return 2

    split_names = ", ".join(splits or cfg["backtest"]["splits"])
    print(f"Wrote {len(paths)} artifacts for {split_names} to {paths['manifest'].parent}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
