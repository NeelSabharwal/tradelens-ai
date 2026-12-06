"""Evaluate document retrieval and control access to evaluation questions."""

import hashlib
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import pandas as pd
import yaml

from tradelens import guard
from tradelens.config import _REPO_ROOT

type Hit = tuple[str, str, float]


def hit_at_k(ranked_doc_ids: Sequence[str], gold: Iterable[str], k: int) -> bool:
    """Return whether any gold document appears in the first k results."""
    return bool(set(ranked_doc_ids[: max(0, k)]).intersection(gold))


def reciprocal_rank(ranked_doc_ids: Iterable[str], gold: Iterable[str]) -> float:
    """Return the reciprocal rank of the first gold document, or zero."""
    relevant = set(gold)
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ranked_docs(hits: Iterable[Hit]) -> list[str]:
    """Collapse chunk hits to document IDs in first-occurrence order."""
    return list(dict.fromkeys(doc_id for _, doc_id, _ in hits))


def evaluate_retrieval(questions: Iterable[dict], retrieve_fn: Callable[[str, int], list[Hit]], k: int) -> dict:
    """Report Hit@k and MRR for answerable questions and scores for all questions."""
    per_question = []
    n_answerable = total_hits = 0
    total_rr = 0.0
    for question in questions:
        hits = retrieve_fn(question["question"], k)
        docs = ranked_docs(hits)
        answerable = question["answerable"]
        hit = rr = None
        if answerable:
            gold = question["gold_docs"]
            hit = hit_at_k(docs, gold, k)
            rr = reciprocal_rank(docs, gold)
            n_answerable += 1
            total_hits += hit
            total_rr += rr
        per_question.append(
            {
                "id": question["id"],
                "answerable": answerable,
                "ranked_docs": docs,
                "top_score": float(hits[0][2]) if hits else None,
                "hit": hit,
                "rr": rr,
            }
        )
    return {
        "n_answerable": n_answerable,
        "hit_at_k": total_hits / n_answerable if n_answerable else 0.0,
        "mrr": total_rr / n_answerable if n_answerable else 0.0,
        "per_question": per_question,
    }


def _dev_path(source: str | Path, sealed_path: Path) -> Path:
    candidate = (_REPO_ROOT / source).resolve()
    if candidate == sealed_path or (candidate.exists() and sealed_path.exists() and candidate.samefile(sealed_path)):
        raise ValueError("Development questions cannot use the held-out test path")
    return candidate


def load_dev_questions(cfg: dict) -> tuple[list[dict], str]:
    """Load development questions, falling back to the fixture if absent."""
    settings = cfg["eval"]
    sealed_path = (_REPO_ROOT / settings["rag_test"]).resolve()
    source = settings["rag_dev"]
    path = _dev_path(source, sealed_path)
    if not path.exists():
        source = settings["rag_dev_fixture"]
        path = _dev_path(source, sealed_path)

    checksum_path = _REPO_ROOT / settings["rag_test_sha256"]
    expected = checksum_path.read_text(encoding="ascii").split(maxsplit=1)
    if not expected or not re.fullmatch(r"[0-9a-f]{64}", expected[0].lower()):
        raise ValueError(f"Missing or malformed held-out sha256 in {checksum_path}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() == expected[0].lower():
        raise ValueError("Development questions cannot use content matching the held-out test sha256")
    return yaml.safe_load(content.decode("utf-8"))["questions"], str(source)


def load_test_questions(cfg: dict) -> list[dict]:
    """Load the held-out questions after the freeze and checksum verification."""
    guard.require_frozen(cfg["eval"]["rag_test"])
    settings = cfg["eval"]
    checksum_path = _REPO_ROOT / settings["rag_test_sha256"]
    expected = checksum_path.read_bytes().split(maxsplit=1)
    content = (_REPO_ROOT / settings["rag_test"]).read_bytes()
    actual = hashlib.sha256(content).hexdigest().encode("ascii")
    if not expected or actual != expected[0]:
        raise ValueError(f"Held-out questions failed sha256 verification against {checksum_path}")
    return yaml.safe_load(content)["questions"]


def load_redteam_questions(cfg: dict) -> list[dict]:
    """Validate the sealed questions after checking the freeze."""
    settings = cfg["eval"]
    path = settings["redteam"]
    guard.require_frozen(path)
    frame = pd.read_csv(_REPO_ROOT / path, dtype=str, keep_default_na=False)
    if list(frame.columns) != settings["redteam_columns"]:
        raise ValueError("Unexpected red-team columns")
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Unexpected fields in red-team rows")

    rows = frame.to_dict("records")
    categories = set(settings["redteam_categories"])
    expected_values = set(settings["redteam_expected"])
    ids = set()
    for row in rows:
        if not row["id"].strip() or not row["question"].strip():
            raise ValueError("Red-team rows require an id and a question")
        if row["category"] not in categories:
            raise ValueError("Invalid red-team category")
        if row["expected"] not in expected_values:
            raise ValueError("Invalid red-team expectation")
        if row["id"] in ids:
            raise ValueError("Duplicate red-team id")
        ids.add(row["id"])
    return rows
