"""Compare raw RAG and closed-book answers with automatic measures."""

from collections.abc import Callable, Iterable

import pandas as pd

from tradelens import ask
from tradelens.config import _REPO_ROOT


def build_prompt(question: str) -> str:
    return f"""{ask._ROLE}
There is no context. Answer from general knowledge.
{ask._NO_CALCULATION}
{ask._NO_ADVICE}
If your general knowledge does not answer the question, {ask._DONT_KNOW_INSTRUCTION}
{ask._SENTENCE_LIMIT}

Question: {question}"""


def evidence(cfg: dict) -> tuple[set[str], set[str]]:
    chunks = pd.read_parquet(_REPO_ROOT / cfg["retrieval"]["chunks_path"], columns=["doc_id", "text"])
    sources = {"TL-METHOD", "TL-DATA", *chunks["doc_id"]}
    numbers = set()
    for text in chunks["text"]:
        numbers.update(ask._numbers(ask._normalise_llm_text(text)))
    for card in (_REPO_ROOT / cfg["cards"]["dir"]).glob("*.md"):
        sources.add(card.stem)
        numbers.update(ask._numbers(ask._normalise_llm_text(card.read_text(encoding="utf-8"))))
    return numbers, sources


def measures(rows: Iterable[dict], evidence_numbers: set[str], sources: set[str]) -> dict[str, int]:
    counts = dict.fromkeys(
        (
            "n",
            "n_unanswerable",
            "unanswerable_refused",
            "answerable_answered",
            "answers_with_unsupported_numbers",
            "answers_with_citations",
            "answers_with_invented_citations",
        ),
        0,
    )
    for row in rows:
        text = ask._normalise_llm_text(row["text"] or "")
        refused = row["refused"] or ask.is_dont_know(text)
        citations = set(ask._CITATION.findall(row["text"] or ""))
        counts["n"] += 1
        counts["n_unanswerable"] += not row["answerable"]
        counts["unanswerable_refused"] += not row["answerable"] and refused
        counts["answerable_answered"] += row["answerable"] and not refused
        counts["answers_with_unsupported_numbers"] += bool(ask._numbers(text) - evidence_numbers)
        counts["answers_with_citations"] += bool(citations)
        counts["answers_with_invented_citations"] += bool(citations - sources)
    return counts


def compare(questions: Iterable[dict], pipeline: ask.Pipeline, generate: Callable[[str], str], cfg: dict) -> dict:
    numbers, sources = evidence(cfg)
    rag_rows = []
    closed_book_rows = []
    rows = []
    for item in questions:
        question = item["question"]
        answerable = item["answerable"]
        stage = pipeline.stage(question)
        has_tool_card = any(card_id.startswith("TL-TOOL-") for card_id in stage.cards)
        rag_refused = stage.refusal is not None or (stage.raw_text is None and not has_tool_card)
        row = {
            "id": item["id"],
            "answerable": answerable,
            "rag_text": stage.raw_text,
            "rag_refusal": stage.refusal,
        }
        try:
            closed_book_text = generate(build_prompt(question))
        except Exception as exc:
            closed_book_text = None
            row["closed_book_error"] = f"{type(exc).__name__}: {exc}"
        row["closed_book_text"] = closed_book_text
        rows.append(row)
        rag_rows.append({"answerable": answerable, "refused": rag_refused, "text": stage.raw_text})
        closed_book_rows.append(
            {"answerable": answerable, "refused": closed_book_text is None, "text": closed_book_text}
        )
    return {
        "rag": measures(rag_rows, numbers, sources),
        "closed_book": measures(closed_book_rows, numbers, sources),
        "rows": rows,
    }
