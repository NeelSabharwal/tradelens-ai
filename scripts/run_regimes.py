"""Write the configured market regime artifacts for the requested splits."""

import argparse
import sys

from tradelens import guard, regimes
from tradelens.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", help="Comma-separated split names (default: from config)")
    args = parser.parse_args()

    try:
        splits = None
        if args.splits is not None:
            splits = guard.check_splits(split.strip() for split in args.splits.split(","))
        output = regimes.run_regimes(load_config(), splits)
    except guard.SealedSplitError as exc:
        print(exc, file=sys.stderr)
        return 2

    print(f"Wrote market regime artifacts with K={output['k']} to {output['dir']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
