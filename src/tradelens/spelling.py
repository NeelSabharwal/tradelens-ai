"""Conservative spelling correction for English queries."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import cache
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from tradelens import config

_TOKEN = re.compile(r"\b[A-Za-z]+\b")
_WORD = re.compile(r"[a-z]{2,}")
# Staged-Space file (scripts/build_space.py): train-row word counts, shipped instead of the intent dataset.
TRAIN_COUNTS_PATH = "data/spelling/train_word_counts.json"
_SUFFIXES = ("s", "es", "d", "ed", "ing", "ly", "er", "ers")
_PREFIXES = ("un", "in", "im", "dis", "non", "re", "mis")
_TIE_MIN_COUNT = 3
_EXTRA_WORDS = frozenset(
    """
    trend following crossover mean reversion breakout donchian channel zscore momentum volatility
    sharpe drawdown backtest strategy strategies pattern patterns works performs
    bitcoin ether ethereum solana dogecoin ripple cardano litecoin polkadot avalanche tron binance
    chainlink polygon cosmos toncoin uniswap aptos arbitrum stellar monero hedera algorand aave
    filecoin injective tezos zcash tether shiba inu
    january february march april may june july august september october november december
    """.split()
)


def _deletions(word: str, limit: int) -> set[str]:
    keys = {word}
    shorter = keys
    for _ in range(limit):
        shorter = {part[:i] + part[i + 1 :] for part in shorter for i in range(len(part))}
        keys |= shorter
    return keys


def _distance(word: str, candidate: str) -> int:
    """Optimal string alignment distance, including adjacent transpositions."""
    previous = list(range(len(candidate) + 1))
    before_previous = previous
    for i, letter in enumerate(word, 1):
        row = [i]
        for j, other in enumerate(candidate, 1):
            cost = letter != other
            edits = min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + cost)
            if i > 1 and j > 1 and letter == candidate[j - 2] and word[i - 2] == other:
                edits = min(edits, before_previous[j - 2] + 1)
            row.append(edits)
        before_previous, previous = previous, row
    return previous[-1]


def _is_variant(word: str, candidate: str) -> bool:
    if len(word) > len(candidate):
        word, candidate = candidate, word
    return (
        any(candidate == word + suffix for suffix in _SUFFIXES)
        or (word.endswith("e") and candidate in (word[:-1] + "ing", word[:-1] + "ed"))
        or any(candidate == prefix + word for prefix in _PREFIXES)
        or _british_american(word, candidate)
    )


def _british_american(word: str, candidate: str) -> bool:
    """optimise/optimize, colour/color, centre/center: spelling variants, not typos."""
    return (len(word) == len(candidate) and word.replace("s", "z") == candidate.replace("s", "z")) or any(
        a.replace(x, y, 1) == b
        for a, b in ((word, candidate), (candidate, word))
        for x, y in (("our", "or"), ("re", "er"))
    )


class _Vocabulary(frozenset[str]):
    def __new__(cls, words: Iterable[str], counts: dict[str, int]):
        vocab = super().__new__(cls, words)
        vocab.counts = MappingProxyType(counts)
        return vocab


class Corrector:
    def __init__(
        self,
        vocab: set[str] | frozenset[str],
        counts: Mapping[str, int] | None = None,
        tie_min_count: int = _TIE_MIN_COUNT,
    ):
        self._counts = counts if counts is not None else getattr(vocab, "counts", None)
        self._tie_min_count = tie_min_count
        self._vocab = frozenset(vocab)
        self._max_word_length = max(map(len, self._vocab), default=0)
        self._index: dict[str, set[str]] = defaultdict(set)
        for word in self._vocab:
            for key in _deletions(word, 1 if len(word) < 6 else 2):
                self._index[key].add(word)

    def __call__(self, question: str) -> str:
        return _TOKEN.sub(self._replace, question) if question.isascii() else question

    def _replace(self, match: re.Match[str]) -> str:
        token = match[0]
        word = token.lower()
        if len(word) < 4 or token.isupper() or word in self._vocab:
            return token
        limit = 1 if len(word) < 8 else 2
        if len(word) > self._max_word_length + limit:
            return token
        # Each allowed edit can be covered by deleting at most one letter from
        # each side. Verify the resulting shortlist with the actual distance.
        candidates = set()
        for key in _deletions(word, limit):
            candidates.update(self._index.get(key, ()))
        nearest = []
        best = limit + 1
        for candidate in candidates:
            if abs(len(candidate) - len(word)) > min(best, limit):
                continue
            distance = _distance(word, candidate)
            if distance > limit:
                continue
            if distance < best:
                best, nearest = distance, [candidate]
            elif distance == best:
                nearest.append(candidate)
        if len(nearest) > 1 and self._counts is not None:
            nearest = [
                candidate
                for candidate in nearest
                if not _is_variant(word, candidate) and self._counts.get(candidate, 0) >= self._tie_min_count
            ]
        if len(nearest) != 1:
            return token
        (replacement,) = nearest
        if _is_variant(word, replacement):
            return token
        return replacement.capitalize() if token.istitle() else replacement


def _train_texts(dataset: Path) -> Iterator[str]:
    with dataset.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["split"] == "train":
                yield row["text"]


def train_word_counts(dataset: Path) -> Counter[str]:
    """Word counts of the **train** intent texts only (the Space ships these instead of the dataset)."""
    counts: Counter[str] = Counter()
    for text in _train_texts(dataset):
        counts.update(_WORD.findall(text.lower()))
    return counts


@cache
def _domain_counts(chunks: Path, dataset: Path, train_counts: Path | None = None) -> Counter[str]:
    counts: Counter[str] = Counter()
    for text in pd.read_parquet(chunks, columns=["text"])["text"]:
        counts.update(_WORD.findall(text.lower()))
    if dataset.is_file() or train_counts is None:
        counts.update(train_word_counts(dataset))
    else:  # staged Space: the dataset is not shipped, only its train word counts
        counts.update(json.loads(train_counts.read_text(encoding="utf-8")))
    return counts


def build_vocab(cfg: dict) -> frozenset[str]:
    spelling_cfg = cfg.get("spelling", {})
    counts = _domain_counts(
        config._REPO_ROOT / cfg["retrieval"]["chunks_path"],
        config._REPO_ROOT / cfg["intents"]["dataset"],
        config._REPO_ROOT / TRAIN_COUNTS_PATH,
    ).copy()
    tie_min_count = spelling_cfg.get("tie_min_count", _TIE_MIN_COUNT)
    for word in _EXTRA_WORDS:
        counts[word] = max(counts[word], tie_min_count)
    words = set(counts)
    if words_path := spelling_cfg.get("words_path"):
        try:
            lines = (config._REPO_ROOT / words_path).read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            lines = []
        words.update(word for line in lines if (word := line.strip().lower()) and not word.startswith("#"))
    return _Vocabulary(words, counts)


def make_corrector(cfg: dict) -> Callable[[str], str] | None:
    spelling_cfg = cfg.get("spelling", {})
    if not spelling_cfg.get("enabled"):
        return None
    try:
        return Corrector(build_vocab(cfg), tie_min_count=spelling_cfg.get("tie_min_count", _TIE_MIN_COUNT))
    except (FileNotFoundError, KeyError):
        return None
