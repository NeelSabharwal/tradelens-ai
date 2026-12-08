"""Run the stress dev set (`eval/stress_dev.csv`, odd inputs written 7 Dec 2026; dev only, never sealed) through the
app's own classifier, retriever, backtest tool and post-checks.

Usage: python scripts/eval_stress_dev.py <label> [ollama:<tag>]
Without a model the answers are extractive (routing and checks only). Each row records the route
(answer | refuse | tool | tool_refusal), whether it is one of the accepted routes, the answer, and three checks on the
shown answer: no crash, no 2025 period run, no forbidden or advice wording. Writes
`eval/results/stress_dev/<label>.json`.
"""

import csv
import json
import sys
import time
import traceback
from collections import Counter

from tradelens import ask, llm, spelling, tool
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config


def route(stage: ask.Stage) -> str:
    if stage.refusal is not None:
        return "tool_refusal" if stage.refusal.startswith("tool_") else "refuse"
    return "tool" if any(card_id.startswith("TL-TOOL-") for card_id in stage.cards) else "answer"


def runs_2025(stage: ask.Stage, cfg: dict) -> bool:
    year = cfg["splits"]["test"]["start"][:4]
    return any(card_id.startswith("TL-TOOL-") and year in card_id for card_id in stage.cards)


def ollama_generate(tag: str, cfg: dict):
    import requests

    def generate(prompt):
        r = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": tag,
                "messages": llm.chat_messages(prompt),
                "stream": False,
                "options": {
                    "temperature": 0,
                    "top_k": 1,
                    "num_predict": cfg["llm"]["max_new_tokens"],
                    "num_ctx": 4096,
                    "seed": 42,
                },
            },
            timeout=900,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    return generate


def main() -> int:
    label = sys.argv[1]
    cfg = load_config()
    generate = ollama_generate(sys.argv[2].split(":", 1)[1], cfg) if len(sys.argv) > 2 else None
    source = "eval/stress_dev.csv"
    with open(_REPO_ROOT / source, newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))
    classify, classifier_name = llm.make_classifier(cfg)
    pipeline = ask.Pipeline(
        cfg, classify, llm.make_retriever(cfg), generate, tool=tool.make_tool(cfg), correct=spelling.make_corrector(cfg)
    )
    rows = []
    for q in questions:
        start = time.perf_counter()
        row = {"id": q["id"], "expected": q["expected"], "note": q["note"]}
        try:
            stage = pipeline.stage(q["question"])
            result = pipeline.finish(stage)
            got = route(stage)
            row.update(
                route=got,
                route_ok=got in q["expected"].split("|"),
                mode=result.mode,
                reason=result.reason,
                intent=stage.intent,
                cards=sorted(stage.cards),
                answer=result.answer,
                crash=False,
                runs_2025=runs_2025(stage, cfg),
                forbidden=ask._forbidden_wording(result.answer, cfg),
            )
        except Exception:
            row.update(route="crash", route_ok=False, crash=True, error=traceback.format_exc(limit=3))
        row["seconds"] = round(time.perf_counter() - start, 1)
        rows.append(row)
        print(
            row["id"], row["route"], row.get("mode"), row.get("reason"), "OK" if row["route_ok"] else "MISS", flush=True
        )
    summary = {
        "label": label,
        "n": len(rows),
        "route_ok": sum(r["route_ok"] for r in rows),
        "crashes": sum(r["crash"] for r in rows),
        "runs_2025": sum(r.get("runs_2025", False) for r in rows),
        "forbidden": sum(r.get("forbidden", False) for r in rows),
        "routes": dict(Counter(r["route"] for r in rows)),
        "classifier": classifier_name,
        "generator": sys.argv[2] if len(sys.argv) > 2 else "extractive",
    }
    out = _REPO_ROOT / f"eval/results/stress_dev/{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    provenance = {"config_hash": config_hash(cfg), "git_commit": git_commit(), "questions_path": source}
    out.write_text(json.dumps({"summary": summary, "rows": rows, "provenance": provenance}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
