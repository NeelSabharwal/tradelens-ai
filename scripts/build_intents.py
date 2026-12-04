"""Build the configured intent dataset with MiniLM embeddings."""

import sys

from tradelens.config import load_config
from tradelens.intents import _owner_seeds_path, build_dataset


def main() -> int:
    cfg = load_config()
    try:
        # Check before loading the model, which may require a download.
        _owner_seeds_path(cfg)
        from sentence_transformers import SentenceTransformer

        counts = build_dataset(cfg, SentenceTransformer(cfg["models"]["embedding"], device="cpu"))
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Rows: {counts['n_rows']}")
    print(f"Classes: {counts['class_counts']}")
    print(f"Splits: {counts['split_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
