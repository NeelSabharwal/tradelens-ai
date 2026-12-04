"""Evaluate dense retrieval on the development questions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sentence_transformers import SentenceTransformer

from tradelens.config import config_hash, git_commit, load_config
from tradelens.index import Retriever, chunks_digest, load
from tradelens.rag_eval import evaluate_retrieval, load_dev_questions


def main() -> int:
    cfg = load_config()
    questions, source = load_dev_questions(cfg)
    retrieval = cfg["retrieval"]
    model = cfg["models"]["embedding"]
    chunks = pd.read_parquet(retrieval["chunks_path"])
    index = load(retrieval["index_path"], chunks_digest(chunks))
    retriever = Retriever(chunks, index, SentenceTransformer(model))

    k = retrieval["k"]
    report = evaluate_retrieval(questions, retriever.search, k)
    report["k"] = k
    report["hit_target"] = retrieval["hit_target"]
    report["provenance"] = {
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "questions_path": source,
        "embedding_model": model,
        "chunks_path": retrieval["chunks_path"],
        "index_path": retrieval["index_path"],
    }
    output = Path("eval/results/retrieval_dev.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        staged = Path(temp_dir) / output.name
        staged.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output)

    print(f"Hit@{k} = {report['hit_at_k']:.1%}, MRR = {report['mrr']:.4f} ({source}). Wrote {output}.")
    if report["n_answerable"] and report["hit_at_k"] < report["hit_target"]:
        print(f"Hit@{k} is below the {report['hit_target']:.0%} target for BM25 and reciprocal-rank fusion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
