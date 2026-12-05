"""Build and query a FAISS index over normalised chunk embeddings."""

import fcntl
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
import pandas as pd

from tradelens.config import _REPO_ROOT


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


def write_configured_index(cfg: dict) -> tuple[Path, int]:
    """Build and publish a dense index for the configured chunk table."""
    from sentence_transformers import SentenceTransformer

    retrieval = cfg["retrieval"]
    chunks = pd.read_parquet(_REPO_ROOT / retrieval["chunks_path"])
    embedder = SentenceTransformer(cfg["models"]["embedding"])
    index = build_index(chunks, embedder)
    output = _REPO_ROOT / retrieval["index_path"]
    save(index, output, chunks_digest(chunks))
    return output, index.ntotal


def chunks_digest(df: pd.DataFrame) -> str:
    """Hash the ordered chunk IDs, document IDs and texts as newline-separated JSON rows."""
    digest = hashlib.sha256()
    for row in df[["chunk_id", "doc_id", "text"]].itertuples(index=False, name=None):
        digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@contextmanager
def _lock_directory(directory: Path, mode: int) -> Iterator[None]:
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, mode)
        yield
    finally:
        os.close(directory_fd)


def save(index: faiss.IndexFlatIP, path: str | Path, digest: str) -> None:
    """Stage and publish a FAISS index and its chunk digest."""
    path = Path(path)
    checksum = path.with_name(path.name + ".sha256")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        staged_checksum = Path(temp_dir) / checksum.name
        faiss.write_index(index, str(staged))
        index_sha = hashlib.sha256(staged.read_bytes()).hexdigest()
        staged_checksum.write_text(f"{digest} {index_sha}\n", encoding="ascii")
        with _lock_directory(path.parent, fcntl.LOCK_EX):
            # An interrupted publication leaves the index without a valid sidecar.
            checksum.unlink(missing_ok=True)
            staged.replace(path)
            staged_checksum.replace(checksum)


def load(path: str | Path, expected_digest: str | None = None) -> faiss.IndexFlatIP:
    """Read a saved flat inner-product index and optionally verify its chunk digest."""
    path = Path(path)
    if expected_digest is None:
        index = faiss.read_index(str(path))
    else:
        checksum = path.with_name(path.name + ".sha256")
        try:
            with _lock_directory(path.parent, fcntl.LOCK_SH):
                recorded = checksum.read_text(encoding="ascii").split()
                if len(recorded) != 2 or recorded[0] != expected_digest:
                    raise ValueError(f"FAISS index at {path} does not match the chunk table digest")
                if hashlib.sha256(path.read_bytes()).hexdigest() != recorded[1]:
                    raise ValueError(f"FAISS index bytes at {path} do not match the hash recorded with its chunk table")
                index = faiss.read_index(str(path))
        except FileNotFoundError as exc:
            raise ValueError(f"Missing chunk digest for {path}") from exc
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
