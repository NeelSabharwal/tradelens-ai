"""Build the configured FAISS index from the chunk table."""

from tradelens.config import load_config
from tradelens.index import write_configured_index


def main() -> int:
    output, count = write_configured_index(load_config())
    print(f"Wrote {count} vectors to {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
