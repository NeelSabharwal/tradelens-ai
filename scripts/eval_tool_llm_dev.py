"""Evaluate method explanations on the backtest tool's dev questions using a local Ollama server.

Usage: python scripts/eval_tool_llm_dev.py <label> ollama:<tag>
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tradelens import ask, llm, spelling, tool  # noqa: E402
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="Filename stem for the JSON report")
    parser.add_argument("model", metavar="ollama:<tag>")
    args = parser.parse_args()
    if not args.label or args.label in {".", ".."} or Path(args.label).name != args.label:
        parser.error("label must be a filename stem")
    backend, _, tag = args.model.partition(":")
    if backend != "ollama" or not tag:
        parser.error("model must use the form ollama:<tag>")

    cfg = load_config()
    source = "eval/tool_dev.yaml"
    questions = yaml.safe_load((_REPO_ROOT / source).read_text(encoding="utf-8"))["questions"]
    seed = 42

    def generate(prompt: str) -> str:
        response = requests.post(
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
                    "seed": seed,
                },
            },
            timeout=900,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    classifier, _ = llm.make_classifier(cfg)
    pipeline = ask.Pipeline(
        cfg,
        classifier,
        llm.make_retriever(cfg),
        generate,
        tool=tool.make_tool(cfg),
        correct=spelling.make_corrector(cfg),
    )
    rows = []
    for question in questions:
        if question["expected"] != "run":
            continue
        start = time.perf_counter()
        stage = pipeline.stage(question["question"])
        result = pipeline.finish(stage)
        rows.append(
            {
                "id": question["id"],
                "mode": result.mode,
                "reason": result.reason,
                "seconds": time.perf_counter() - start,
                "raw": stage.raw_text,
                "answer": result.answer,
            }
        )

    summary = {
        "n": len(rows),
        "n_llm_accepted": sum(row["mode"] == "llm" for row in rows),
        "rejections": dict(Counter(row["reason"] for row in rows if row["mode"] != "llm")),
        "median_seconds": median(row["seconds"] for row in rows) if rows else None,
    }
    report = {
        "summary": summary,
        "rows": rows,
        "provenance": {
            "config_hash": config_hash(cfg),
            "git_commit": git_commit(),
            "questions_path": source,
            "model": args.model,
            "seed": seed,
        },
    }
    out = _REPO_ROOT / "eval/results/tool_llm_dev" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
