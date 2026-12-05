"""Compare retrieval and refusal settings on development questions."""

import json
import re
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path

from tradelens import ask, rag_eval


def retrieval_refusal_grid(
    questions: Iterable[dict],
    classify: Callable[[str], tuple[str, float]],
    retrieve: Callable[[str, int], list[dict]],
    cfg: dict,
    ks: Iterable[int],
    taus: dict[str, float | None],
) -> list[dict]:
    """Measure document ranking independently of the answer pipeline's refusals."""
    answerable, unanswerable = [], []
    for item in questions:
        (answerable if item["answerable"] else unanswerable).append(item)

    def retrieve_passages(question: str, k: int) -> list[dict]:
        # A rank-only retriever can omit display metadata. Preserve it when supplied.
        return [
            {"text": "", "title": "", "source": "", "licence": "", "url": "", **hit} for hit in retrieve(question, k)
        ]

    rows = []
    for k in ks:
        hits = 0
        rr = 0.0
        for item in answerable:
            ranked = list(dict.fromkeys(hit["doc_id"] for hit in retrieve(item["question"], k)))
            hits += rag_eval.hit_at_k(ranked, item["gold_docs"], k)
            rr += rag_eval.reciprocal_rank(ranked, item["gold_docs"])

        for label, tau in taus.items():
            cfg_k = deepcopy(cfg)
            cfg_k["retrieval"]["k"] = k
            if tau is None:
                cfg_k["ask"]["keyword_min_fraction"] = 0
            pipeline = ask.Pipeline(cfg_k, classify, retrieve_passages, generate=None, tau=tau)
            rows.append(
                {
                    "k": k,
                    "tau": label,
                    "tau_value": tau,
                    "hits": hits,
                    "n_answerable": len(answerable),
                    "mrr": rr / len(answerable) if answerable else 0.0,
                    "false_refusals": sum(pipeline.answer(item["question"]).mode == "refused" for item in answerable),
                    "correct_refusals": sum(
                        pipeline.answer(item["question"]).mode == "refused" for item in unanswerable
                    ),
                    "n_unanswerable": len(unanswerable),
                }
            )
    return rows


def _model_size(row: dict) -> tuple[float, str]:
    label = row["model"]
    match = re.search(r"(\d+(?:\.\d+)?)B\b", label, re.IGNORECASE)
    return (float(match[1]) if match else float("inf"), label)


def generation_rows(folder: str | Path) -> list[dict]:
    """Read generation comparisons in ascending model size."""
    rows = []
    for path in sorted(Path(folder).glob("*.json")):
        summary = json.loads(path.read_text(encoding="utf-8")).get("summary")
        if not isinstance(summary, dict) or not summary.get("label"):
            continue
        rows.append(
            {
                "model": summary["label"],
                "n_generated": summary["n_generated"],
                "accepted": summary["n_llm_accepted"],
                "rejections": summary["rejections"],
                "median_seconds": summary.get("median_seconds_generated"),
            }
        )
    return sorted(rows, key=_model_size)
