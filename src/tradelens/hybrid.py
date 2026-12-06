"""Fuse dense and lexical rankings or rerank dense candidates."""

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from math import fsum, log1p

import numpy as np
import pandas as pd

MODES = ("dense", "hybrid", "hybrid_rerank", "dense_rerank")
_WORD = re.compile(r"[a-z0-9]+")

type Hit = tuple[str, str, float]


class BM25:
    def __init__(self, texts: Iterable[str], k1: float, b: float) -> None:
        counts = [Counter(_WORD.findall(text.lower())) for text in texts]
        lengths = np.array([sum(doc.values()) for doc in counts], dtype=float)
        total_length = lengths.sum()
        avg_length = total_length / len(counts) if total_length else 1.0
        self._normalization = k1 * (1 - b + b * lengths / avg_length)
        self._k1 = k1
        self._postings = defaultdict(list)
        for row, doc in enumerate(counts):
            for term, frequency in doc.items():
                self._postings[term].append((row, frequency))
        self._idf = {
            term: log1p((len(counts) - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros_like(self._normalization)
        for term in _WORD.findall(query.lower()):
            for row, tf in self._postings.get(term, ()):
                scores[row] += self._idf[term] * tf * (self._k1 + 1) / (tf + self._normalization[row])
        return scores


def rrf(rankings: Iterable[Iterable[str]], k: int) -> list[tuple[str, float]]:
    """Sum reciprocal ranks and keep first-appearance order on ties."""
    contributions = defaultdict(list)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            contributions[chunk_id].append(1 / (k + rank))
    scores = [(chunk_id, fsum(values)) for chunk_id, values in contributions.items()]
    return sorted(scores, key=lambda hit: hit[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        chunks: pd.DataFrame,
        dense_search: Callable[[str, int], list[Hit]],
        dense_score: Callable[[str, list[str]], Iterable[float]],
        settings: dict,
        rerank: Callable[[str, list[str]], Iterable[float]] | None = None,
        rerank_depth: int | None = None,
    ) -> None:
        self._chunk_ids = chunks["chunk_id"].tolist()
        self._doc_ids = dict(zip(self._chunk_ids, chunks["doc_id"], strict=True))
        self._texts = dict(zip(self._chunk_ids, chunks["text"], strict=True))
        self._bm25 = BM25(chunks["text"], settings["bm25_k1"], settings["bm25_b"])
        self._depth = settings["depth"]
        self._rrf_k = settings["rrf_k"]
        self._dense_search = dense_search
        self._dense_score = dense_score
        self._rerank = rerank
        self._rerank_depth = rerank_depth or self._depth

    def search(self, q: str, k: int) -> list[Hit]:
        if k <= 0:
            return []
        depth = max(self._depth, k)  # callers ask for extra rows to make room for sealed chunks
        dense_scores = {chunk_id: score for chunk_id, _, score in self._dense_search(q, depth)}
        bm25_scores = self._bm25.scores(q)
        bm25_rows = np.argsort(-bm25_scores, kind="stable")[:depth]
        lexical = [self._chunk_ids[row] for row in bm25_rows if bm25_scores[row] > 0]
        fused = [chunk_id for chunk_id, _ in rrf([dense_scores, lexical], self._rrf_k)]

        if self._rerank is not None and fused:
            candidates = fused[: max(self._rerank_depth, k)]
            rerank_scores = self._rerank(q, [self._texts[chunk_id] for chunk_id in candidates])
            ranked = sorted(zip(candidates, rerank_scores, strict=True), key=lambda hit: hit[1], reverse=True)
            fused = [chunk_id for chunk_id, _ in ranked]

        selected = fused[:k]
        missing = [chunk_id for chunk_id in selected if chunk_id not in dense_scores]
        if missing:
            dense_scores.update(zip(missing, self._dense_score(q, missing), strict=True))
        return [(chunk_id, self._doc_ids[chunk_id], float(dense_scores[chunk_id])) for chunk_id in selected]


class DenseRerankRetriever:
    def __init__(
        self,
        dense_search: Callable[[str, int], list[Hit]],
        texts: dict[str, str],
        rerank: Callable[[str, list[str]], Iterable[float]],
        depth: int,
    ) -> None:
        self._dense_search = dense_search
        self._texts = texts
        self._rerank = rerank
        self._depth = depth

    def search(self, q: str, k: int) -> list[Hit]:
        if k <= 0:
            return []
        candidates = self._dense_search(q, max(self._depth, k))
        scores = self._rerank(q, [self._texts[chunk_id] for chunk_id, _, _ in candidates])
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda hit: hit[1], reverse=True)
        return [(chunk_id, doc_id, float(score)) for (chunk_id, doc_id, _), score in ranked[:k]]


def choose_mode(rows: Sequence[dict]) -> str:
    """Rank modes by MRR, Hit@k, and correct refusals, in that order."""
    best = max(
        rows,
        key=lambda row: (row["mrr"], row["hit_at_k"], row["correct_refusals"], -MODES.index(row["mode"])),
    )
    return best["mode"]
