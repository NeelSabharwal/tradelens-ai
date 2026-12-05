"""Compare market regime methods. For the test split, use scripts/run_test_eval.py quant."""

import argparse
import sys

from tradelens import guard, regimes_v2
from tradelens.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", help="Comma-separated split names (default: from config)")
    parser.add_argument("--k", type=int, help="Override the training K selection")
    args = parser.parse_args()

    cfg = load_config()
    splits = cfg["backtest"]["splits"] if args.splits is None else [s.strip() for s in args.splits.split(",")]
    try:
        if "test" in splits:
            raise guard.SealedSplitError("Use scripts/run_test_eval.py quant for the test split after FREEZE=1.")
        output = regimes_v2.run_regimes_v2(cfg, splits, k=args.k)
    except guard.SealedSplitError as exc:
        print(exc, file=sys.stderr)
        return 2

    print(f"Wrote {output['summary']['method']} regime artifacts with K={output['k']} to {output['dir']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
