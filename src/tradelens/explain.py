"""Summarize the routing and retrieval evidence for an answer."""

GUARDS = {
    "out_of_scope": "The intent classifier marked the question as out of scope.",
    "no_match": "No retrieved passage met the retrieval threshold.",
    "empty_question": "The question was empty.",
    "retrieval_unavailable": "Source retrieval was unavailable.",
    "dont_know": "The model answered “I don't know.”",
    "none": "The answer used the retrieved sources.",
}

FALLBACK_NOTE = (
    "The top class was below the classifier's confidence threshold, so the question was routed to the fallback intent."
)


def decision(result, probabilities=None) -> dict:
    guard = result.reason
    if guard not in GUARDS and result.mode in {"llm", "extractive"}:
        guard = "none"
    tau = result.tau
    return {
        "intent": result.intent,
        "confidence": result.confidence,
        "probabilities": (
            sorted(probabilities.items(), key=lambda item: item[1], reverse=True) if probabilities is not None else None
        ),
        "tau": tau,
        "best_score": result.best_score,
        "retrieval": [
            {
                "chunk_id": source["chunk_id"],
                "title": source["title"],
                "score": source["score"],
                "passes_tau": tau is not None and source["score"] >= tau,
            }
            for source in result.sources
        ],
        "guard": guard,
        "guard_text": GUARDS.get(guard, guard),
    }


def decision_markdown(result, probabilities=None) -> str:
    summary = decision(result, probabilities)
    intent = summary["intent"] or "—"
    confidence = summary["confidence"]
    if confidence is not None:
        intent = f"{intent} ({confidence:.2f})"
    lines = [str(summary["guard_text"] or ""), "", f"**Intent** {intent}"]
    if summary["probabilities"] is not None:
        lines.extend(["", "| Class | Probability |", "| --- | ---: |"])
        lines.extend(f"| {label} | {probability:.2f} |" for label, probability in summary["probabilities"])
        if summary["probabilities"] and summary["probabilities"][0][0] != summary["intent"]:
            lines.extend(["", FALLBACK_NOTE])

    tau = summary["tau"]
    threshold = f"{tau:.2f}" if tau is not None else "—"
    lines.extend(["", f"**Retrieval threshold (τ)** {threshold}"])
    if summary["retrieval"]:
        lines.extend(["", "| Chunk | Title | Score | Passes τ |", "| --- | --- | ---: | --- |"])
        for row in summary["retrieval"]:
            chunk_id = row["chunk_id"].replace("|", r"\|")
            title = " ".join(row["title"].splitlines()).replace("|", r"\|")
            passes = "—" if tau is None else ("Yes" if row["passes_tau"] else "No")
            lines.append(f"| {chunk_id} | {title} | {row['score']:.2f} | {passes} |")
    return "\n".join(lines)
