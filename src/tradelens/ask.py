"""Answer questions from retrieved passages and prepared results cards."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite

from tradelens.config import _REPO_ROOT

REFUSAL_OOS = (
    "TradeLens analyses historical BTC/ETH hourly data and cites research sources. "
    "It cannot forecast prices or give trading advice."
)
NOT_FOUND = "I couldn't find this in the TradeLens sources."
DONT_KNOW = "I don't have that information in the TradeLens sources."
EXTRACTIVE_HEADER = "Generation is unavailable right now; here are the most relevant passages:"
VOLUME_NOTE = "Order-flow analysis is limited to kline taker-buy fields, with no order book or trade-level data."
CITATION_REMINDER = "End every sentence with the ID of the context block it uses, in brackets, e.g. [QC08]."

_SYSTEM = f"""You are TradeLens, a research assistant for historical crypto trading patterns.
Answer ONLY from the context. Each context block starts with its ID in brackets.
After every sentence that uses the context, cite the ID like [QC08] or [TL-RESULTS-P2-TEST].
Numbers: copy them exactly from a TL-RESULTS block. Never calculate, estimate or invent numbers.
Never predict future prices or give buy/sell advice.
If the context does not answer the question, reply exactly:
"{DONT_KNOW}"
Maximum 5 sentences."""

_CARDS_BY_INTENT = {
    "momentum_trend": ("P1", "REGIMES"),
    "mean_reversion": ("P2",),
    "volatility_regime": ("P3", "REGIMES"),
}
_CITATION = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]")
_CONTEXT_LABEL = re.compile(rf"^(?:[^\n]+? — )?{_CITATION.pattern} (\([^\n]+\))$", re.MULTILINE)
_NUMBER = re.compile(
    r"(?:(?<![A-Za-z\d.\-])[+\-−]?|(?<=\d-))"
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?"
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_SOURCE_FIELDS = ("title", "source", "licence", "url", "score")
_USE_CONFIG_TAU = object()


@dataclass(frozen=True)
class Stage:
    """Data returned by the inference worker for post-processing."""

    question: str
    intent: str | None = None
    confidence: float | None = None
    hits: list[dict] = field(default_factory=list)
    cards: dict[str, str] = field(default_factory=dict)
    raw_text: str | None = None
    refusal: str | None = None
    generation_failed: bool = False

    @property
    def best_score(self) -> float | None:
        return self.hits[0]["score"] if self.hits else None


@dataclass(frozen=True)
class AskResult:
    mode: str
    intent: str | None
    confidence: float | None
    answer: str
    sources: list[dict]
    cards: dict[str, str]
    reason: str | None
    best_score: float | None
    tau: float | None


def cards_for_intent(intent: str, cfg: dict) -> list[str]:
    """Return card IDs in display order, subject to the split guard."""
    from tradelens import guard

    split = cfg["ask"]["card_split"]
    guard.check_splits([split])
    return [f"TL-RESULTS-{pattern}-{split.upper()}" for pattern in _CARDS_BY_INTENT.get(intent, ())]


def _hit_label(hit: dict) -> str:
    return f"({hit['title']}, {hit['source']})"


def build_prompt(question: str, hits: list[dict], cards: dict[str, str], *, citation_reminder: bool = False) -> str:
    """Assemble the fixed prompt with context in retrieval order."""
    chunks = [f"[{hit['doc_id']}] {_hit_label(hit)}\n{hit['text']}" for hit in hits]
    context = "\n\n".join([*chunks, *(text.rstrip() for text in cards.values())])
    prompt = f"{_SYSTEM}\n\nContext:\n{context}\n\nQuestion: {question}"
    if citation_reminder:
        prompt += f"\n{CITATION_REMINDER}"
    return prompt


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(_CITATION.sub(" ", text)))


class Pipeline:
    def __init__(
        self,
        cfg: dict,
        classify: Callable[[str], tuple[str, float]],
        retrieve: Callable[[str, int], list[dict]],
        generate: Callable[[str], str] | None = None,
        tau=_USE_CONFIG_TAU,
    ):
        self.cfg = cfg
        self.classify = classify
        self.retrieve = retrieve
        self.generate = generate
        self.tau = cfg["retrieval"]["tau"] if tau is _USE_CONFIG_TAU else tau

    def stage(self, question: str) -> Stage:
        question = question.strip()
        if not question:
            return Stage(question, refusal="empty_question")

        intent, prob = self.classify(question)
        confidence = float(prob)
        settings = self.cfg["ask"]
        if intent == "out_of_scope" and confidence >= settings["refuse_p"]:
            return Stage(question, intent, confidence, refusal="out_of_scope")

        hits = [dict(hit, score=float(hit["score"])) for hit in self.retrieve(question, self.cfg["retrieval"]["k"])]
        if not hits:
            return Stage(question, intent, confidence, refusal="no_match")
        best_score = hits[0]["score"]
        if (self.tau is None and best_score <= 0) or (self.tau is not None and best_score < self.tau):
            return Stage(question, intent, confidence, hits, refusal="no_match")

        card_dir = _REPO_ROOT / self.cfg["cards"]["dir"]
        cards = {
            card_id: (card_dir / f"{card_id}.md").read_text(encoding="utf-8")
            for card_id in cards_for_intent(intent, self.cfg)
        }
        if self.generate is None:
            return Stage(question, intent, confidence, hits, cards)

        prompt = build_prompt(question, hits, cards, citation_reminder=settings.get("citation_reminder", False))
        try:
            raw_text = self.generate(prompt)
        except Exception:
            return Stage(question, intent, confidence, hits, cards, generation_failed=True)
        return Stage(question, intent, confidence, hits, cards, raw_text=raw_text)

    def finish(self, stage: Stage) -> AskResult:
        mode, answer, reason = self._finish_text(stage)
        if stage.intent == "volume_orderflow" and mode != "refused":
            answer = f"{answer.rstrip()}\n\n{VOLUME_NOTE}"
        return AskResult(
            mode=mode,
            intent=stage.intent,
            confidence=stage.confidence,
            answer=answer,
            sources=[{"id": hit["doc_id"], **{key: hit[key] for key in _SOURCE_FIELDS}} for hit in stage.hits],
            cards=stage.cards,
            reason=reason,
            best_score=stage.best_score,
            tau=self.tau,
        )

    def _finish_text(self, stage: Stage) -> tuple[str, str, str | None]:
        if stage.refusal == "empty_question":
            return "refused", "Type a question to get started.", stage.refusal
        if stage.refusal == "out_of_scope":
            return "refused", REFUSAL_OOS, stage.refusal
        if stage.refusal == "no_match":
            answer = NOT_FOUND
            if stage.best_score is None:
                answer += " No passages were retrieved."
                if self.tau is not None:
                    answer += f" Threshold: {self.tau:.2f}."
            elif self.tau is None:
                answer += f" Best score {stage.best_score:.2f}. Keyword matches require a positive score."
            else:
                answer += f" Best score {stage.best_score:.2f} < threshold {self.tau:.2f}."
            return "refused", answer, stage.refusal

        if stage.raw_text is None:
            reason = "generation_failed" if stage.generation_failed else "extractive_backend"
        else:
            answer = stage.raw_text.strip()
            if answer == DONT_KNOW:
                return "refused", DONT_KNOW, "dont_know"
            answer, reason = _check_answer(answer, stage, self.cfg)
            if reason is None:
                return "llm", answer, None
        return "extractive", self._extractive(stage), reason

    def _extractive(self, stage: Stage) -> str:
        settings = self.cfg["ask"]
        passages = []
        for hit in stage.hits[: settings["extractive_passages"]]:
            sentences = _SENTENCE_BREAK.split(hit["text"].strip())
            text = " ".join(sentences[: settings["extractive_sentences"]])
            passages.append(f"{text} [{hit['doc_id']}]")
        return "\n\n".join([EXTRACTIVE_HEADER, *passages, *(text.rstrip() for text in stage.cards.values())])

    def answer(self, question: str) -> AskResult:
        return self.finish(self.stage(question))


def _check_answer(answer: str, stage: Stage, cfg: dict) -> tuple[str, str | None]:
    from tradelens.cards import forbidden_phrases

    valid_ids = {hit["doc_id"] for hit in stage.hits} | stage.cards.keys()
    answer = _CITATION.sub(lambda match: match[0] if match[1] in valid_ids else "", answer).strip()
    if not _CITATION.search(answer):
        return answer, "no_valid_citations"
    context = [*(hit["text"] for hit in stage.hits), *stage.cards.values()]
    labels = {_hit_label(hit) for hit in stage.hits}
    labels.update(label for text in context for _, label in _CONTEXT_LABEL.findall(text))
    prose = _CITATION.sub(" ", answer)
    for label in sorted(labels, key=len, reverse=True):
        prose = prose.replace(label, " ")
    if sum(any(map(str.isalnum, word)) for word in prose.split()) < cfg["ask"].get("min_answer_words", 0):
        return answer, "too_short"
    numbers = _numbers(answer)
    if numbers:
        evidence = _numbers("\n".join(context))
        if numbers - evidence:
            return answer, "unsupported_number"
    if forbidden_phrases(answer, cfg):
        return answer, "forbidden_wording"
    return answer, None


def choose_tau(answerable_scores: Sequence[float], unanswerable_scores: Sequence[float]) -> dict:
    """Select the smallest midpoint with maximum balanced accuracy."""
    n_answerable, n_unanswerable = len(answerable_scores), len(unanswerable_scores)
    scores = sorted(set(answerable_scores) | set(unanswerable_scores))
    if not n_answerable or not n_unanswerable or len(scores) < 2 or not all(map(isfinite, scores)):
        raise ValueError("Threshold selection requires both classes and at least two distinct finite scores")

    candidates = []
    for low, high in pairwise(scores):
        tau = (low + high) / 2
        kept = sum(score >= tau for score in answerable_scores)
        refused = sum(score < tau for score in unanswerable_scores)
        candidates.append(
            {
                "tau": tau,
                "balanced_accuracy": (kept / n_answerable + refused / n_unanswerable) / 2,
                "answerable_kept": kept,
                "unanswerable_refused": refused,
            }
        )
    # Compare the integer numerators so exact ties keep the first (smallest) midpoint.
    best = max(
        candidates, key=lambda row: row["answerable_kept"] * n_unanswerable + row["unanswerable_refused"] * n_answerable
    )
    return {**best, "candidates": candidates}
