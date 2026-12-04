"""Build and query a FAISS index over normalised chunk embeddings."""

from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
import pandas as pd


def _encode(embedder, texts: list[str]) -> np.ndarray:
    return np.ascontiguousarray(embedder.encode(texts, normalize_embeddings=True), dtype=np.float32)


def build_index(chunks_df: pd.DataFrame, embedder) -> faiss.IndexFlatIP:
    """Index chunk texts in dataframe row order."""
    if chunks_df.empty:
        return faiss.IndexFlatIP(embedder.get_sentence_embedding_dimension())
    vectors = _encode(embedder, chunks_df["text"].tolist())
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save(index: faiss.IndexFlatIP, path: str | Path) -> None:
    """Write a complete FAISS index before replacing the destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        faiss.write_index(index, str(staged))
        staged.replace(path)


def load(path: str | Path) -> faiss.IndexFlatIP:
    """Read a saved flat inner-product index."""
    index = faiss.read_index(str(path))
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError(f"Expected a FAISS IndexFlatIP at {path}")
    return index


class Retriever:
    """Use the chunk table in the same row order as the index build."""

    def __init__(self, chunks_df: pd.DataFrame, index: faiss.IndexFlatIP, embedder) -> None:
        if len(chunks_df) != index.ntotal:
            raise ValueError("The chunk table and FAISS index have different row counts")
        self._chunk_ids = chunks_df["chunk_id"].tolist()
        self._doc_ids = chunks_df["doc_id"].tolist()
        self._index = index
        self._embedder = embedder

    def search(self, question: str, k: int) -> list[tuple[str, str, float]]:
        """Return up to k chunk hits in descending similarity order."""
        n_hits = min(k, self._index.ntotal)
        if n_hits <= 0:
            return []
        scores, rows = self._index.search(_encode(self._embedder, [question]), n_hits)
        return [
            (self._chunk_ids[row], self._doc_ids[row], float(score))
            for row, score in zip(rows[0], scores[0], strict=True)
        ]
