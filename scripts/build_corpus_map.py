"""Project the prepared retrieval embeddings onto a two-dimensional corpus map."""

import json

import faiss
import pandas as pd

from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config
from tradelens.corpus_map import build_map


def main() -> None:
    cfg = load_config()
    retrieval = cfg["retrieval"]
    chunks = pd.read_parquet(_REPO_ROOT / retrieval["chunks_path"])
    index = faiss.read_index(str(_REPO_ROOT / retrieval["index_path"]))
    embeddings = index.reconstruct_n(0, index.ntotal)
    assert len(chunks) == len(embeddings), "FAISS embeddings must align with chunks"
    mapped = build_map(chunks, embeddings, cfg)
    settings = cfg["corpus_map"]
    path = _REPO_ROOT / settings["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_parquet(path, index=False)
    provenance = {"config_hash": config_hash(cfg), "git_commit": git_commit(), "seed": settings["seed"]}
    path.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
