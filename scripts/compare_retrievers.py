"""Compare retrieval modes and calibrate refusal thresholds on development questions."""

import csv
import json

from tradelens import ask, hybrid, llm, rag_eval
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config


def evaluate_mode(cfg: dict, mode: str, questions: list[dict]) -> dict:
    settings = {**cfg["retrieval"], "mode": mode}
    retrieve = llm.make_retriever({**cfg, "retrieval": settings})
    best_scores = []

    def search(question: str, k: int) -> list[rag_eval.Hit]:
        hits = [(hit["chunk_id"], hit["doc_id"], hit["score"]) for hit in retrieve(question, k)]
        # A query without hits always refuses. Use a finite score below the cosine range for threshold selection.
        best_scores.append(max((score for _, _, score in hits), default=-2.0))
        return hits

    report = rag_eval.evaluate_retrieval(questions, search, settings["k"])
    answerable_scores = []
    unanswerable_scores = []
    for row, score in zip(report["per_question"], best_scores, strict=True):
        scores = answerable_scores if row["answerable"] else unanswerable_scores
        scores.append(score)

    threshold = ask.choose_tau(answerable_scores, unanswerable_scores)
    return {
        "mode": mode,
        "hit_at_k": report["hit_at_k"],
        "mrr": report["mrr"],
        "hit_at_1": sum(row["rr"] == 1.0 for row in report["per_question"]) / report["n_answerable"],
        "tau": threshold["tau"],
        "correct_refusals": threshold["unanswerable_refused"],
        "false_refusals": report["n_answerable"] - threshold["answerable_kept"],
    }


def main() -> int:
    cfg = load_config()
    questions, source = rag_eval.load_dev_questions(cfg)
    rows = [evaluate_mode(cfg, mode, questions) for mode in hybrid.MODES]
    chosen_mode = hybrid.choose_mode(rows)
    tau = next(row["tau"] for row in rows if row["mode"] == chosen_mode)
    report = {
        "k": cfg["retrieval"]["k"],
        "rows": rows,
        "provenance": {"config_hash": config_hash(cfg), "git_commit": git_commit(), "questions_path": source},
    }

    output = _REPO_ROOT / "eval/results/retriever_compare_dev.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    tables = _REPO_ROOT / "reports/tables"
    tables.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (tables / "retriever_compare_dev.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    headers = ["Mode", f"Hit@{report['k']}", "MRR", "Hit@1", "τ", "Correct refusals", "False refusals"]
    cells = [headers, ["---"] * len(fields), *([str(row[field]) for field in fields] for row in rows)]
    markdown = "\n".join("| " + " | ".join(line) + " |" for line in cells)
    (tables / "retriever_compare_dev.md").write_text(markdown + "\n", encoding="utf-8")

    print(f"Chosen mode: {chosen_mode}, τ = {tau!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
