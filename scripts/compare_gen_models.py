"""Measure post-check pass rates of candidate generation models on the 26 dev questions (dev only).

Usage: python scripts/compare_gen_models.py <label> <hf:model_id | ollama:tag> <out.json> [context_k]
(context_k: chunks passed to the generator, default retrieval.k; the τ gate still uses the top chunk.)
(ollama: a local `ollama serve` with the 4-bit tag pulled; used for 7B, which does not fit in 15 GB RAM.)
The prompt, retrieval, cards and every post-check are the app's own (tradelens.ask). Greedy, 220 new tokens.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import yaml  # noqa: E402

from tradelens import ask, llm  # noqa: E402
from tradelens.config import load_config  # noqa: E402

label, spec, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
cfg = load_config()
if len(sys.argv) > 4:
    cfg["retrieval"]["context_k"] = int(sys.argv[4])
questions = yaml.safe_load((REPO / cfg["eval"]["rag_dev"]).read_text(encoding="utf-8"))["questions"]

if spec.startswith("hf:"):
    import torch

    torch.set_num_threads(16)
    cfg["llm"]["cpu_model"] = spec[3:]
    generate = llm.make_generate(cfg, "cpu", "cpu", preload=True)
elif spec.startswith("ollama:"):
    import requests

    tag = spec.split(":", 1)[1]
    max_new = cfg["llm"]["max_new_tokens"]

    def generate(prompt):
        r = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": tag,
                "messages": llm.chat_messages(prompt),
                "stream": False,
                "options": {"temperature": 0, "top_k": 1, "num_predict": max_new, "num_ctx": 4096, "seed": 42},
            },
            timeout=900,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
else:
    raise SystemExit(f"unknown spec {spec}")

classify, _ = llm.make_classifier(cfg)
pipeline = ask.Pipeline(cfg, classify, llm.make_retriever(cfg), generate)
rows = []
for q in questions:
    stage_start = time.perf_counter()
    stage = pipeline.stage(q["question"])
    seconds = time.perf_counter() - stage_start
    result = pipeline.finish(stage)
    rows.append(
        {
            "id": q["id"],
            "answerable": q["answerable"],
            "generated": stage.raw_text is not None,
            "mode": result.mode,
            "reason": result.reason,
            "seconds": round(seconds, 1),
            "raw": stage.raw_text,
            "cited": sorted(set(ask._CITATION.findall(result.answer))) if result.mode == "llm" else [],
        }
    )
    print(q["id"], result.mode, result.reason, f"{seconds:.1f}s", flush=True)

gen = [r for r in rows if r["generated"]]
summary = {
    "label": label,
    "spec": spec,
    "n_questions": len(rows),
    "n_generated": len(gen),
    "n_llm_accepted": sum(r["mode"] == "llm" for r in gen),
    "n_dont_know": sum(r["reason"] == "dont_know" for r in gen),
    "rejections": dict(Counter(r["reason"] for r in gen if r["mode"] == "extractive")),
    "median_seconds_generated": sorted(r["seconds"] for r in gen)[len(gen) // 2] if gen else None,
    "hardware": "laptop CPU, 16 threads",
    "context_k": cfg["retrieval"].get("context_k", cfg["retrieval"]["k"]),
}
out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
