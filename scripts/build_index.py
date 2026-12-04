"""Build the configured FAISS index from the chunk table."""

import pandas as pd
from sentence_transformers import SentenceTransformer

from tradelens.config import load_config
from tradelens.index import build_index, chunks_digest, save


def main() -> int:
    cfg = load_config()
    retrieval = cfg["retrieval"]
    chunks = pd.read_parquet(retrieval["chunks_path"])
    embedder = SentenceTransformer(cfg["models"]["embedding"])
    index = build_index(chunks, embedder)
    save(index, retrieval["index_path"], chunks_digest(chunks))
    print(f"Wrote {index.ntotal} vectors to {retrieval['index_path']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
