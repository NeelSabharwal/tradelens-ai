# Brief: `dense_rerank` retrieval mode (Tier: CRITICAL — refusal path)

Goal: make the first three tests in `tests/test_dense_rerank.py` pass (the config test needs a dev run, which I do
afterwards) and keep every other test green. Don't edit tests, SPEC, configs or protected files. Never open
`eval/rag_test.yaml`, `data/intents/hard*.csv`, `data/intents/outsider*.csv` or `eval/redteam.csv`. Don't run
scripts; don't commit.

## `src/tradelens/hybrid.py`
- `MODES = ("dense", "hybrid", "hybrid_rerank", "dense_rerank")`.
- `class DenseRerankRetriever(dense_search, texts: dict[chunk_id, text], rerank, depth)`.
  `search(q, k) -> list[Hit]`:
  - `[]` for k ≤ 0;
  - otherwise take `dense_search(q, max(depth, k))`, score `rerank(q, [texts[id] ...])`, sort by that score
    descending (stable), and return the top k as `(chunk_id, doc_id, float(rerank_score))`.
- `choose_mode` is unchanged.

## `src/tradelens/llm.py` `make_retriever`
- Accept `dense_rerank`. Build the `CrossEncoder(settings["reranker"]["model"], device=device)` exactly as for
  `hybrid_rerank`, and share that code. Wrap the dense `search` in
  `hybrid.DenseRerankRetriever(search, texts, rerank, settings["reranker"]["depth"])`.
- The sealed-chunk over-fetch in `retrieve` stays as is.

## Checks
`scripts/compare_retrievers.py` already loops over `hybrid.MODES`, so it will report the new mode, with τ chosen on its
scores. Nothing to change there.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes, except `test_config_uses_dense_rerank_with_a_dev_tau_and_k4`,
which I finish after the dev run. `.venv/bin/ruff check .` is clean.
