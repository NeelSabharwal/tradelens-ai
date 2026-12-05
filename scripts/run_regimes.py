"""Write market regime artifacts. For the test split, use scripts/run_test_eval.py quant."""

import argparse
import sys

from tradelens import guard, regimes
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
        output = regimes.run_regimes(cfg, guard.check_splits(splits))
    except guard.SealedSplitError as exc:
        print(exc, file=sys.stderr)
        return 2

    print(f"Wrote market regime artifacts with K={output['k']} to {output['dir']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
