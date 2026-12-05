"""Build the chunk table with the configured MiniLM tokenizer."""

from tradelens.chunking import write_configured_chunks
from tradelens.config import load_config


def main() -> int:
    output, count = write_configured_chunks(load_config())
    print(f"Wrote {count} chunks to {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
