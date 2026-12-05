# Brief: EXT-R1, BM25 + dense fusion and a cross-encoder reranker (Tier: CRITICAL, refusal path AC6.2)

Worktree: `/home/neelsabharwal/projects/tradelens-r1` (branch `feat/ext-r1-hybrid`). It has no `.venv`, so use:
- `V=/home/neelsabharwal/projects/tradelens-ai/.venv/bin`
- `PYTHONPATH=$PWD/src nice -n 19 $V/python -m pytest -q -m "not slow" -p no:cacheprovider`

Make `tests/test_hybrid_retrieval.py` pass and keep every other test green. The config already has
`retrieval.mode: dense`, plus `retrieval.hybrid` and `retrieval.reranker`. The target is SPEC §1.1 E3.

## 1. New `src/tradelens/hybrid.py` (no new dependency)
- `BM25(texts, k1, b)`:
  - Tokens are lowercase `[a-z0-9]+` words, with no stop-word removal.
  - Idf is `ln(1 + (N - df + 0.5)/(df + 0.5))`. The standard tf saturation uses `k1` and `b` with the average doc length.
  - `.scores(query) -> np.ndarray`, with one score per text.
- `rrf(rankings, k) -> list[(id, score)]`: Σ 1/(k + rank), with ranks starting at 1. Sort descending; ties keep the order
  of first appearance.
- `HybridRetriever(chunks, dense_search, dense_score, settings, rerank=None, rerank_depth=None)`.
  - `dense_search(q, n) -> [(chunk_id, doc_id, cosine)]`.
  - `dense_score(q, chunk_ids) -> [cosine]`.
  - `rerank(q, texts) -> [score]`.
  - `.search(q, k) -> [(chunk_id, doc_id, dense_cosine)]`:
    - Fuse the dense top `depth` and the BM25 top `depth`. BM25 drops zero-score chunks, and the BM25 text is the chunk `text`.
    - With `rerank`, reorder the fused top `rerank_depth or depth` by the cross-encoder score on the chunk text
      (stable on ties), then take k.
    - Every returned score is that chunk's dense cosine. Use the value from `dense_search` when present, and
      `dense_score` otherwise.
- `choose_mode(rows)`: pick the highest `mrr`, then `hit_at_k`, then `correct_refusals`. Exact ties go to the order
  dense, hybrid, hybrid_rerank.

## 2. `src/tradelens/ask.py`
- The τ / keyword gate and `best_score` use `max(hit["score"] for hit in hits)` instead of `hits[0]["score"]`. Dense
  results are unchanged, since their first hit is the max.
- Change nothing else in ask.

## 3. `src/tradelens/llm.py::make_retriever`
- Dispatch on `settings.get("mode", "dense")`. `dense` is exactly as now.
- `hybrid` and `hybrid_rerank` wrap `index.Retriever.search` and a `dense_score` that encodes the question once and
  dots it with `faiss_index.reconstruct(row)` vectors. Map chunk ids to rows.
- Only `hybrid_rerank` loads `sentence_transformers.CrossEncoder(settings["reranker"]["model"], device=device)`.
- Keep the sealed-doc filtering exactly as now, for every mode.

## 4. New `scripts/compare_retrievers.py` (dev only; it runs real models, but you do not run it)
- For each mode, on `rag_eval.load_dev_questions(cfg)`:
  - Hit@k, MRR, and Hit@1 via `evaluate_retrieval`;
  - τ re-picked with `ask.choose_tau` on that mode's best returned scores (answerable vs unanswerable);
  - correct refusals and false refusals at that τ.
- Write `eval/results/retriever_compare_dev.json` (rows plus provenance: config hash, git commit) and
  `reports/tables/retriever_compare_dev.{csv,md}`.
- Print `choose_mode(rows)` and its τ. Do not edit the config; Claude applies the choice.
- It must never contain the string `rag_test`.

## 5. Targets and runner
- `src/tradelens/targets.py`: add `("rag_mrr", "MRR ≥ 0.75", "rag", partial(_summary_value, "mrr"), lambda v: v >= 0.75)`.
- On ZeroGPU (`app/app.py`), the GPU stage builds the retriever through `llm.make_retriever(CFG, device="cuda")`
  already. No app change is needed beyond what make_retriever does. Check that `tests/test_app*.py` stay green.

## Rules
- Pytest only (`-m "not slow"`). Don't download models or run the compare script. Never touch `eval/rag_test.yaml`,
  the sealed files or FREEZE.
- Out of scope: `tests/`, `configs/`, `data/`, `artifacts/`, `coord/`.

## Done
- The full not-slow suite passes.
- `$V/ruff check .` is clean, and `ruff format --check` passes on the changed files.
- Do not commit.
