"""Build the licensed core corpus from the configured sources."""

import logging
import sys

from tradelens.config import load_config
from tradelens.corpus import (
    ArxivFetcher,
    BinanceFetcher,
    CorpusError,
    QuantConnectFetcher,
    WikipediaFetcher,
    build_corpus,
)


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    cfg = load_config()
    fetchers = {
        "QuantConnect": QuantConnectFetcher(cfg),
        "Wikipedia": WikipediaFetcher(cfg),
        "arXiv": ArxivFetcher(cfg),
        "Binance": BinanceFetcher(cfg),
    }
    try:
        result = build_corpus(cfg, fetchers)
    except CorpusError as exc:
        print(exc, file=sys.stderr)
        return 1

    minimum = cfg["corpus"]["min_core_docs"]
    print(f"core documents: {result['n_core']} (min {minimum})")
    if result["changed"]:
        print(f"changed since the recorded manifest: {', '.join(result['changed'])}")
    if result["failed"]:
        print(f"failed: {', '.join(result['failed'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
