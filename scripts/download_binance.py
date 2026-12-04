"""Download the configured monthly Binance Vision archives."""

import sys

from tradelens.config import load_config
from tradelens.data import ChecksumError, download_all


def main() -> int:
    cfg = load_config()
    try:
        paths = download_all(cfg)
    except ChecksumError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Verified {len(paths)} monthly archives for {len(cfg['data']['symbols'])} symbols.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
