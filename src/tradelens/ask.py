"""Answer questions from retrieved passages and prepared results cards."""

import re
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from html import unescape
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
QUOTA_HEADER = (
    "The free GPU quota for this visitor is used up right now (log in to Hugging Face for a larger daily quota); "
    "here are the most relevant passages:"
)
EXTRACTIVE_TOOL_HEADER = (
    "Generation is unavailable right now; here is the backtest card computed by the TradeLens engine:"
)
QUOTA_TOOL_HEADER = (
    "The free GPU quota for this visitor is used up right now (log in to Hugging Face for a larger daily quota); "
    "here is the backtest card computed by the TradeLens engine:"
)
VOLUME_NOTE = "Order-flow analysis is limited to kline taker-buy fields, with no order book or trade-level data."
CITATION_REMINDER = "End every sentence with the ID of the context block it uses, in brackets, e.g. [QC08]."
_RESULTS_NUMBERS = "Numbers: copy them exactly from a TL-RESULTS block."
USE_ALL_SOURCES = (  # live check 6 Dec 2026: answers quoted only the top chunk
    "Use every context block that helps answer the question, not only the first, and cite each one you use."
)
TOOL_RULES = (
    "The figures are computed by the backtest engine and shown to the reader separately. "
    "Explain in at most 3 sentences how the pattern and the backtest method work. "
    "Write no numbers, digits or percentages (no years, dates, window lengths, parameter values or pattern codes "
    "such as P1), and do not compare the pattern with buy-and-hold."
)
ENGINE_TOOL_HEADER = "Here is the backtest computed by the TradeLens engine:"

_SYSTEM = f"""You are TradeLens, a research assistant for historical crypto trading patterns.
Answer ONLY from the context. Each context block starts with its ID in brackets.
After every sentence that uses the context, cite the ID like [QC08] or [TL-RESULTS-P2-TEST].
{_RESULTS_NUMBERS} Never calculate, estimate or invent numbers.
Never predict future prices or give buy/sell advice.
If the context does not answer the question, reply exactly:
"{DONT_KNOW}"
{USE_ALL_SOURCES}
Maximum 5 sentences."""

_TOOL_SYSTEM = f"""You are TradeLens, a research assistant for historical crypto trading patterns.
The backtest engine has already answered the question; the reader sees its figures above your text.
{TOOL_RULES}
Use ONLY the context. Each context block starts with its ID in brackets.
After every sentence, cite the ID like [QC08] or the TL-TOOL card ID.
Never predict future prices or give buy/sell advice."""

_CARDS_BY_INTENT = {
    "momentum_trend": ("P1", "REGIMES"),
    "mean_reversion": ("P2",),
    "volatility_regime": ("P3", "REGIMES"),
}
_CITATION = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]")
_BRACKET_GROUP = re.compile(r"\[([^\[\]]*)\]")
_CITATION_OR_BRACKET = re.compile(rf"{_CITATION.pattern}|[\[\]]")
_CONTEXT_LABEL = re.compile(rf"^(?:[^\n]+? — )?{_CITATION.pattern} (\([^\n]+\))$", re.MULTILINE)
_NUMBER = re.compile(r"[A-Za-z0-9_.,%/=+\-−]*\d[A-Za-z0-9_.,%/=+\-−]*")
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,])")
_PERCENT_SPACE = re.compile(r"[ \t]+(?=%)")
_TOOL_PERCENT = re.compile(r"%|\b(?:percent|per\s+cent)\b", re.IGNORECASE)
_TOOL_COMPARISON = re.compile(
    r"\b(?:better|worse|outperform\w*|underperform\w*|beat|beats|beating)\b"
    r"|\b(?:more|less|higher|lower|greater|smaller|stronger|weaker)\b[^.\[]*\bthan\b"
    r"[^.\[]*\b(?:buy[- ]and[- ]hold|holding)\b",
    re.IGNORECASE,
)
_ADVICE = re.compile(
    r"\b(?:(?:you|traders|investors)\s+should\s+"
    r"(?:buy|sell|purchase|short|go\s+long|go\s+short|enter|exit)"
    r"|(?:I|we)\s+recommend\s+(?:buying|selling|purchasing|shorting)"
    r"|(?:buy|sell|purchase)\s+(?:bitcoin|btc|eth|ether|ethereum)\s+(?:now|today|tomorrow)"
    r"|(?:you|we|I|one)\s+(?:could|should|can|might|may)\s+(?:go|be)\s+(?:long|short)"
    r"|(?:open|enter|take)\s+(?:a\s+)?(?:long|short)(?:\s+\w+){0,2}\s+position\s+"
    r"(?:now|today|tomorrow|this\s+week)"
    r"|(?:is|are)\s+(?:set|likely|expected|poised)\s+to\s+"
    r"(?:rise|fall|climb|drop|rally|crash|go\s+up|go\s+down)"
    r"|will\s+(?:rise|fall|climb|drop|rally|crash|go\s+up|go\s+down|outperform|underperform))\b",
    re.IGNORECASE,
)
_LINK_START = re.compile(r"!?\[")
_HTML = re.compile(r"""<!--[\s\S]*?-->|</?[A-Za-z][\w:-]*(?=[\s/>])(?:[^<>"']|"[^"]*"|'[^']*')*>""")
_MARKUP_CHARS = str.maketrans("", "", "*~`#<>|\\")
_URL = re.compile(r"""(?:\b[a-z][a-z0-9+.-]*://|(?<![\w/:])//|(?<![\w.])www\.)[^\s<>"']+""", re.IGNORECASE)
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
    message: str | None = None
    tool_summary: str | None = None

    @property
    def best_score(self) -> float | None:
        return max(hit["score"] for hit in self.hits) if self.hits else None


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


def log_exception(where: str, exc: BaseException, *, reason: str | None = None) -> None:
    suffix = f" reason={reason}" if reason is not None else ""
    print(f"tradelens: {where} failed: {type(exc).__module__}.{type(exc).__qualname__}{suffix}", file=sys.stderr)
    # Source lines can contain exception messages as string literals.
    frames = [
        (frame.f_code.co_filename, lineno, frame.f_code.co_name, "")
        for frame, lineno in traceback.walk_tb(exc.__traceback__)
    ]
    traceback.print_list(frames, file=sys.stderr)
    sys.stderr.flush()


def cards_for_intent(intent: str, cfg: dict) -> list[str]:
    """Return card IDs in display order, subject to the split guard."""
    from tradelens import guard

    split = cfg["ask"]["card_split"]
    guard.check_splits([split])
    return [f"TL-RESULTS-{pattern}-{split.upper()}" for pattern in _CARDS_BY_INTENT.get(intent, ())]


def chunk_is_authorized(doc_id: str) -> bool:
    """Apply the split guard to results cards in the retrieval corpus."""
    if not doc_id.startswith("TL-RESULTS-"):
        return True

    from tradelens import guard

    try:
        guard.check_split(doc_id.rsplit("-", 1)[-1].lower())
    except (guard.SealedSplitError, ValueError):
        return False
    return True


def _hit_label(hit: dict) -> str:
    return f"({hit['title']}, {hit['source']})"


def build_prompt(question: str, hits: list[dict], cards: dict[str, str], *, citation_reminder: bool = False) -> str:
    """Assemble the fixed prompt with context in retrieval order."""
    chunks = [f"[{hit['doc_id']}] {_hit_label(hit)}\n{hit['text']}" for hit in hits]
    card_context = [
        (text.partition("\n\n")[0] if card_id.startswith("TL-TOOL-") else text).rstrip()
        for card_id, text in cards.items()
    ]
    context = "\n\n".join([*chunks, *card_context])
    system = _TOOL_SYSTEM if any(card_id.startswith("TL-TOOL-") for card_id in cards) else _SYSTEM
    prompt = f"{system}\n\nContext:\n{context}\n\nQuestion: {question}"
    if citation_reminder:
        prompt += f"\n{CITATION_REMINDER}"
    return prompt


def _numbers(text: str) -> set[str]:
    text = _PERCENT_SPACE.sub("", _CITATION.sub(" ", text)).replace("−", "-")
    return {
        _THOUSANDS.sub(lambda match: match[0].replace(",", ""), token.rstrip(".,")) for token in _NUMBER.findall(text)
    }


def _forbidden_wording(text: str, cfg: dict) -> bool:
    from tradelens.cards import forbidden_phrases

    text = " ".join(_CITATION.sub(" ", text).replace("_", "").split())
    return bool(forbidden_phrases(text, cfg) or _ADVICE.search(text))


def _matching_delimiter(text: str, start: int, opening: str, closing: str) -> int:
    depth = 1
    for pos in range(start + 1, len(text)):
        char = text[pos]
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return pos
    return -1


def _strip_markdown_links(text: str) -> str:
    parts = []
    start = 0
    for match in _LINK_START.finditer(text):
        if match.start() < start:
            continue
        label_end = _matching_delimiter(text, match.end() - 1, "[", "]")
        if label_end < 0 or text[label_end + 1 : label_end + 2] != "(":
            continue
        url_end = _matching_delimiter(text, label_end + 1, "(", ")")
        if url_end < 0:
            continue
        parts.append(text[start : match.start()])
        if match[0] == "[":
            parts.append(text[match.end() : label_end])
        start = url_end + 1
    parts.append(text[start:])
    return "".join(parts)


def _normalise_llm_text(raw: str) -> str:
    """Reduce Markdown and HTML to the text used for display and checks."""
    while (decoded := unescape(raw)) != raw:
        raw = decoded
    text = _HTML.sub("", raw).translate(_MARKUP_CHARS)
    while (stripped := _strip_markdown_links(text)) != text:
        text = stripped
    return " ".join(_URL.sub("", text).split())


def _clean_citations(text: str, valid_ids: set[str]) -> str:
    def remove_invalid(match: re.Match) -> str:
        return match[0] if _CITATION.fullmatch(match[0]) and match[1] in valid_ids else ""

    while (cleaned := _BRACKET_GROUP.sub(remove_invalid, text)) != text:
        text = cleaned

    # Keep the brackets on valid citations while stripping unmatched brackets from the prose.
    text = _CITATION_OR_BRACKET.sub(lambda match: match[0] if match[1] else "", text)
    return " ".join(text.split())


class Pipeline:
    def __init__(
        self,
        cfg: dict,
        classify: Callable[[str], tuple[str, float]],
        retrieve: Callable[[str, int], list[dict]],
        generate: Callable[[str], str] | None = None,
        tau=_USE_CONFIG_TAU,
        *,
        tool=None,
    ):
        self.cfg = cfg
        self.classify = classify
        self.retrieve = retrieve
        self.generate = generate
        self.tau = cfg["retrieval"]["tau"] if tau is _USE_CONFIG_TAU else tau
        self.tool = tool

    def stage(self, question: str) -> Stage:
        question = question.strip()
        if not question:
            return Stage(question, refusal="empty_question")

        intent, prob = self.classify(question)
        confidence = float(prob)
        settings = self.cfg["ask"]
        refuse_p = getattr(self.classify, "refuse_p", None)
        if refuse_p is None:
            refuse_p = settings["refuse_p"]
        if intent == "out_of_scope" and confidence >= refuse_p:
            return Stage(question, intent, confidence, refusal="out_of_scope")

        tool_card = None
        if self.tool:
            from tradelens.tool import ToolCard, ToolRefusal

            try:
                tool_card = self.tool(question)
            except Exception as exc:
                log_exception("tool", exc)
            if isinstance(tool_card, ToolRefusal):
                return Stage(
                    question, intent, confidence, refusal=f"tool_{tool_card.reason}", message=tool_card.message
                )

        try:
            retrieved = self.retrieve(question, self.cfg["retrieval"]["k"])
        except Exception as exc:
            reason = "retrieval_unavailable"
            log_exception("retrieval", exc, reason=reason)
            if tool_card is None:
                return Stage(question, intent, confidence, refusal=reason)
            retrieved = []
        hits = [dict(hit, score=float(hit["score"])) for hit in retrieved if chunk_is_authorized(hit["doc_id"])]
        tool_summary = None
        if tool_card is not None:
            if self.tau is not None:
                hits = [hit for hit in hits if hit["score"] >= self.tau]
            card_id, text = tool_card[:2]
            cards = {card_id: text}
            tool_summary = tool_card.summary if isinstance(tool_card, ToolCard) else text
        else:
            if not hits:
                return Stage(question, intent, confidence, refusal="no_match")
            card_evidence = (  # owner Q4: only the tau (embedding) refusal; the keyword fallback keeps its threshold
                settings.get("card_evidence_passes_tau", False)
                and self.tau is not None
                and intent in _CARDS_BY_INTENT
                and confidence >= settings["refuse_p"]
            )
            if max(hit["score"] for hit in hits) < self._retrieval_threshold and not card_evidence:
                return Stage(question, intent, confidence, hits, refusal="no_match")

            card_dir = _REPO_ROOT / self.cfg["cards"]["dir"]
            cards = {
                card_id: (card_dir / f"{card_id}.md").read_text(encoding="utf-8")
                for card_id in cards_for_intent(intent, self.cfg)
            }
        if self.generate is None:
            return Stage(question, intent, confidence, hits, cards, tool_summary=tool_summary)

        prompt = build_prompt(question, hits, cards, citation_reminder=settings.get("citation_reminder", False))
        try:
            raw_text = self.generate(prompt)
        except Exception as exc:
            log_exception("generation", exc)
            return Stage(question, intent, confidence, hits, cards, generation_failed=True, tool_summary=tool_summary)
        return Stage(question, intent, confidence, hits, cards, raw_text=raw_text, tool_summary=tool_summary)

    @property
    def _retrieval_threshold(self) -> float:
        return self.cfg["ask"].get("keyword_min_fraction", 0.6) if self.tau is None else self.tau

    def finish(self, stage: Stage, *, unavailable: str | None = None, include_source_text: bool = False) -> AskResult:
        mode, answer, reason = self._finish_text(stage, unavailable=unavailable)
        if mode == "extractive":
            print(
                f"tradelens: answer mode=extractive reason={reason} intent={stage.intent}", file=sys.stderr, flush=True
            )
        elif mode == "refused":
            print(f"tradelens: answer mode=refused reason={reason}", file=sys.stderr, flush=True)
        if stage.intent == "volume_orderflow" and mode != "refused":
            answer = f"{answer.rstrip()}\n\n{VOLUME_NOTE}"
        source_fields = (*_SOURCE_FIELDS, "text") if include_source_text else _SOURCE_FIELDS
        return AskResult(
            mode=mode,
            intent=stage.intent,
            confidence=stage.confidence,
            answer=answer,
            sources=[{"id": hit["doc_id"], **{key: hit[key] for key in source_fields}} for hit in stage.hits],
            cards=stage.cards,
            reason=reason,
            best_score=stage.best_score,
            tau=self.tau,
        )

    def _finish_text(self, stage: Stage, *, unavailable: str | None = None) -> tuple[str, str, str | None]:
        if stage.refusal and stage.refusal.startswith("tool_"):
            return "refused", stage.message, stage.refusal
        if stage.refusal == "empty_question":
            return "refused", "Type a question to get started.", stage.refusal
        if stage.refusal == "out_of_scope":
            return "refused", REFUSAL_OOS, stage.refusal
        if stage.refusal == "retrieval_unavailable":
            return "refused", "Source retrieval is unavailable right now. Please try again.", stage.refusal
        if stage.refusal == "no_match":
            answer = NOT_FOUND
            if stage.best_score is None:
                answer += " No passages were retrieved."
                if self.tau is not None:
                    answer += f" Threshold: {self.tau:.2f}."
            else:
                answer += f" Best score {stage.best_score:.2f} < threshold {self._retrieval_threshold:.2f}."
            return "refused", answer, stage.refusal

        if stage.raw_text is None:
            reason = "generation_failed" if stage.generation_failed else "extractive_backend"
            if unavailable is not None:
                reason = unavailable
            return "extractive", self._extractive(stage, unavailable=unavailable), reason

        answer = _normalise_llm_text(stage.raw_text)
        tool_text = next((text for card_id, text in stage.cards.items() if card_id.startswith("TL-TOOL-")), None)
        bare = " ".join(_CITATION.sub(" ", answer).split()).rstrip(". ")
        if answer == DONT_KNOW or bare == DONT_KNOW.rstrip("."):  # 7B dev run: "<don't know> [WP03]"
            if tool_text is not None:
                return "extractive", self._extractive(stage, rejected=True), "dont_know"
            return "refused", DONT_KNOW, "dont_know"
        answer, reason = _check_answer(answer, stage, self.cfg)
        if reason is None:
            if tool_text is not None:
                summary = stage.tool_summary if stage.tool_summary is not None else tool_text
                answer = f"{summary}\n\n{answer}"
            return "llm", answer, None
        return "extractive", self._extractive(stage, rejected=True), reason

    def _extractive(self, stage: Stage, *, unavailable: str | None = None, rejected: bool = False) -> str:
        tool_cards = [text.rstrip() for card_id, text in stage.cards.items() if card_id.startswith("TL-TOOL-")]
        if tool_cards:
            header = QUOTA_TOOL_HEADER if unavailable == "gpu_quota" else EXTRACTIVE_TOOL_HEADER
            if rejected:  # the LLM ran but its text failed a check: generation was not unavailable
                header = ENGINE_TOOL_HEADER
            if stage.tool_summary is not None and stage.tool_summary.rstrip() not in tool_cards:
                return "\n\n".join([header, stage.tool_summary, *tool_cards])
            return "\n\n".join([header, *tool_cards])
        header = QUOTA_HEADER if unavailable == "gpu_quota" else EXTRACTIVE_HEADER
        settings = self.cfg["ask"]
        passages = []
        for hit in stage.hits[: settings["extractive_passages"]]:
            sentences = _SENTENCE_BREAK.split(_normalise_llm_text(hit["text"]))
            sentences = [sentence for sentence in sentences if sentence and not _forbidden_wording(sentence, self.cfg)]
            text = " ".join(sentences[: settings["extractive_sentences"]])
            if text:
                passages.append(f"{text} [{hit['doc_id']}]")
        return "\n\n".join([header, *passages, *(text.rstrip() for text in stage.cards.values())])

    def answer(self, question: str, *, unavailable: str | None = None, include_source_text: bool = False) -> AskResult:
        return self.finish(self.stage(question), unavailable=unavailable, include_source_text=include_source_text)


def _check_answer(answer: str, stage: Stage, cfg: dict) -> tuple[str, str | None]:
    valid_ids = {hit["doc_id"] for hit in stage.hits} | stage.cards.keys()
    answer = _clean_citations(answer, valid_ids)
    if not _CITATION.search(answer):
        return answer, "no_valid_citations"
    context = [*(hit["text"] for hit in stage.hits), *stage.cards.values()]
    labels = {_hit_label(hit) for hit in stage.hits}
    labels.update(label for text in context for _, label in _CONTEXT_LABEL.findall(text))
    uncited = _CITATION.sub(" ", answer)
    prose = uncited
    for label in sorted(labels, key=len, reverse=True):
        prose = prose.replace(_normalise_llm_text(label), " ")
    if sum(any(map(str.isalnum, word)) for word in prose.split()) < cfg["ask"].get("min_answer_words", 0):
        return answer, "too_short"
    if any(card_id.startswith("TL-TOOL-") for card_id in stage.cards):
        from tradelens.tool import _UNSUPPORTED_SYMBOL

        if any(phrase.rstrip(".").lower() in uncited.lower() for phrase in (DONT_KNOW, NOT_FOUND)):
            return answer, "dont_know"  # live check of #42: never append a not-found sentence to the engine text
        if any(map(str.isdigit, uncited)) or _TOOL_PERCENT.search(uncited):
            return answer, "tool_numbers"
        if _TOOL_COMPARISON.search(uncited):
            return answer, "tool_comparison"
        if _UNSUPPORTED_SYMBOL.search(uncited):
            return answer, "unsupported_asset"
    elif numbers := _numbers(answer):
        evidence = {number for text in context for number in _numbers(_normalise_llm_text(text))}
        if numbers - evidence:
            return answer, "unsupported_number"
    if _forbidden_wording(answer, cfg):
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
