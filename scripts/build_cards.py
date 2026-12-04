"""Write TL-RESULTS cards for the requested splits."""

import argparse
import sys

from tradelens import cards, guard
from tradelens.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", help="Comma-separated split names (default: from config)")
    args = parser.parse_args()

    try:
        splits = None if args.splits is None else [split.strip() for split in args.splits.split(",")]
        output = cards.build_cards(load_config(), splits)
    except guard.SealedSplitError as exc:
        print(exc, file=sys.stderr)
        return 2

    print(f"Wrote {len(output['cards'])} TL-RESULTS cards to {output['dir']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
