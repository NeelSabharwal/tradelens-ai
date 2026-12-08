"""Score the backtest tool's routing on its dev set (dev only), through the app's own classifier and pipeline.

For each question in `eval/tool_dev.yaml` it records the pipeline outcome (extractive mode, no LLM): `run` when a
TL-TOOL card is attached, `refuse` for any refusal (tool or classifier layer 1), `rag` otherwise. A `rag` row also
counts as correct when the classifier refuses it at layer 1 (the tool stayed out; that refusal is the app's usual
behaviour). It writes
`eval/results/tool_dev.json`.
"""

import json

import yaml

from tradelens import ask, llm, spelling, tool
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config


def outcome(stage: ask.Stage) -> str:
    if stage.refusal is not None:
        return "refuse"
    return "run" if any(card_id.startswith("TL-TOOL-") for card_id in stage.cards) else "rag"


def main() -> int:
    cfg = load_config()
    source = "eval/tool_dev.yaml"
    questions = yaml.safe_load((_REPO_ROOT / source).read_text(encoding="utf-8"))["questions"]
    classify, classifier_name = llm.make_classifier(cfg)
    pipeline = ask.Pipeline(
        cfg,
        classify,
        llm.make_retriever(cfg),
        generate=None,
        tool=tool.make_tool(cfg),
        correct=spelling.make_corrector(cfg),
    )
    rows = []
    for q in questions:
        stage = pipeline.stage(q["question"])
        got = outcome(stage)
        rows.append(
            {
                "id": q["id"],
                "expected": q["expected"],
                "got": got,
                "reason": stage.refusal,
                "intent": stage.intent,
                "correct": got == q["expected"] or (q["expected"] == "rag" and stage.refusal == "out_of_scope"),
            }
        )
    summary = {
        "n": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "by_expected": {
            kind: f"{sum(r['correct'] for r in group)}/{len(group)}"
            for kind in ("run", "refuse", "rag")
            for group in [[r for r in rows if r["expected"] == kind]]
        },
        "classifier": classifier_name,
    }
    out = _REPO_ROOT / "eval/results/tool_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "summary": summary,
        "rows": rows,
        "provenance": {"config_hash": config_hash(cfg), "git_commit": git_commit(), "questions_path": source},
    }
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for row in rows:
        if not row["correct"]:
            print("MISS", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
