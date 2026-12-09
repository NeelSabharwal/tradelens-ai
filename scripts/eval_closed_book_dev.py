"""Compare RAG and closed-book answers on the configured rag_dev questions with local Ollama.

Usage: python scripts/eval_closed_book_dev.py <label> ollama:<tag>
"""

import argparse
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tradelens import ask, closed_book, llm, rag_eval, spelling, tool  # noqa: E402
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="Filename stem for the JSON report")
    parser.add_argument("generator", metavar="ollama:<tag>")
    parser.add_argument("--cache", type=Path, help="JSONL of finished generations; a re-run resumes from it")
    args = parser.parse_args()
    if not args.label or args.label in {".", ".."} or Path(args.label).name != args.label:
        parser.error("label must be a filename stem")
    backend, _, tag = args.generator.partition(":")
    if backend != "ollama" or not tag:
        parser.error("generator must use the form ollama:<tag>")

    cfg = load_config()
    questions, source = rag_eval.load_dev_questions(cfg)
    max_new = cfg["llm"]["max_new_tokens"]

    done = {}
    if args.cache and args.cache.is_file():  # greedy + fixed seed, so a cached answer equals a re-generated one
        done = {(r := json.loads(line))["prompt"]: r["answer"] for line in args.cache.read_text().splitlines() if line}

    def generate(prompt: str) -> str:
        if prompt not in done:
            done[prompt] = _generate(prompt)
            if args.cache:
                with args.cache.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"prompt": prompt, "answer": done[prompt]}) + "\n")
        return done[prompt]

    def _generate(prompt: str) -> str:
        response = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": tag,
                "messages": llm.chat_messages(prompt),
                "stream": False,
                "options": {"temperature": 0, "top_k": 1, "num_predict": max_new, "num_ctx": 4096, "seed": 42},
            },
            timeout=900,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    classify, _ = llm.make_classifier(cfg)
    pipeline = ask.Pipeline(
        cfg, classify, llm.make_retriever(cfg), generate, tool=tool.make_tool(cfg), correct=spelling.make_corrector(cfg)
    )
    report = {
        "provenance": {"config_hash": config_hash(cfg), "git_commit": git_commit(), "questions_path": source},
        "label": args.label,
        "generator": args.generator,
        **closed_book.compare(questions, pipeline, generate, cfg),
    }
    out = _REPO_ROOT / "eval/results/closed_book_dev" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
