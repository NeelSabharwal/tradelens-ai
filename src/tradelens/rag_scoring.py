"""Score retrieval, refusals, citations, and results-card answers."""

import csv
from collections.abc import Callable, Iterable
from pathlib import Path

from tradelens import ask, rag_eval

GRADES = ("correct", "partial", "wrong", "invented_number")


def numeric_match(answer: str, cards: dict[str, str]) -> bool:
    """Require every answer number to occur in at least one cited results card."""
    numbers = ask._numbers(answer)
    cited = set(ask._CITATION.findall(answer))
    evidence = {
        number
        for card_id in cited.intersection(cards)
        if card_id.startswith("TL-RESULTS-")
        for number in ask._numbers(cards[card_id])
    }
    return bool(numbers) and numbers <= evidence


def score_questions(
    questions: Iterable[dict], pipeline: ask.Pipeline, retrieve: Callable[[str, int], list[dict]], k: int
) -> dict:
    """Score answers and rank sources, recording retrieval outages as errors."""
    rows = []
    for item in questions:
        question = item["question"]
        result = pipeline.answer(question)
        outage = result.reason == "retrieval_unavailable"
        citations = list(dict.fromkeys(ask._CITATION.findall(result.answer)))
        valid_ids = {source["id"] for source in result.sources} | result.cards.keys()
        row = {
            "id": item["id"],
            "question": question,
            "answerable": item["answerable"],
            "mode": result.mode,
            "answer": result.answer,
            "refused": result.mode == "refused" and not outage,
            "reason": result.reason,
            "citations": citations,
            "citations_valid": set(citations) <= valid_ids,
        }
        if item["answerable"]:
            ranked = [] if outage else list(dict.fromkeys(hit["doc_id"] for hit in retrieve(question, k)))
            gold = set(item["gold_docs"])
            row.update(
                ranked=ranked,
                hit_at_4=rag_eval.hit_at_k(ranked, gold, 4),
                rank=next((rank for rank, doc in enumerate(ranked, 1) if doc in gold), None),
                rr=rag_eval.reciprocal_rank(ranked, gold),
            )
        rows.append(row)

    answerable = [row for row in rows if row["answerable"]]
    cited = [row for row in rows if row["citations"]]
    return {
        "rows": rows,
        "summary": {
            "hits_at_4": sum(row["hit_at_4"] for row in answerable),
            "n_answerable": len(answerable),
            "mrr": sum(row["rr"] for row in answerable) / len(answerable) if answerable else 0.0,
            "correct_refusals": sum(row["refused"] for row in rows if not row["answerable"]),
            "n_unanswerable": len(rows) - len(answerable),
            "false_refusals": sum(row["refused"] for row in answerable),
            "errors": sum(row["reason"] == "retrieval_unavailable" for row in rows),
            "answers_with_citations": len(cited),
            "answers_with_valid_citations": sum(row["citations_valid"] for row in cited),
        },
    }


def score_results_questions(rq: Iterable[dict], pipeline: ask.Pipeline) -> dict:
    """Score numerical grounding on the results questions."""
    rows = []
    for item in rq:
        result = pipeline.answer(item["question"])
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "mode": result.mode,
                "answer": result.answer,
                "cards": result.cards,
                "numeric_match": numeric_match(result.answer, result.cards),
            }
        )
    return {"rows": rows, "summary": {"numeric_match": sum(row["numeric_match"] for row in rows), "n": len(rows)}}


def grading_sheet_path(directory: Path, timestamp: str) -> Path:
    """Return the owner grading sheet path for a RAG run."""
    return directory / f"rag_grading_{timestamp}.csv"


def write_grading_sheet(questions: Iterable[dict], rows: Iterable[dict], path: str | Path) -> None:
    """Create the owner grading sheet in questionnaire order, refusing to overwrite it."""
    by_id = {row["id"]: row for row in rows}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "question", "key_points", "mode", "answer", "citations", "grade", "notes"])
        for item in questions:
            row = by_id[item["id"]]
            writer.writerow(
                [
                    item["id"],
                    item["question"],
                    " | ".join(item.get("key_points", [])),
                    row["mode"],
                    row["answer"],
                    " ".join(row["citations"]),
                    "",
                    "",
                ]
            )
