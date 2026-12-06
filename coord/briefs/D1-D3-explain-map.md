# Brief: D1 "How it decided" panel and D3 corpus map (Tier: routine UI; answers must not change)

Source: owner-approved extension plan, "After freeze" items D1 and D3, built early on a branch. Make
`tests/test_explain_map.py` pass and keep every other test green. Don't edit tests or protected files. Never read
`eval/rag_test.yaml`, `data/intents/hard*.csv`, `data/intents/outsider*.csv` or `eval/redteam.csv`, and never name
them or `rag_test` in `src/` or `scripts/`. No profitability, forecast or advice wording.

## `src/tradelens/ask.py` (only this change)
- In `Pipeline.answer`, each source dict also gets `"chunk_id": hit["chunk_id"]`. `id` stays the doc id. Nothing else
  changes: answer text, refusals and the log lines stay the same.

## `src/tradelens/explain.py` (new)
- `GUARDS`: a dict from reason to a short plain-English sentence. Keys: `out_of_scope` (classifier refusal, layer 1),
  `no_match` (best retrieval score below τ), `empty_question`, `retrieval_unavailable`, `dont_know` (the model
  answered "I don't know"), `none` (no guard fired; answered from sources).
- `decision(result, probabilities=None) -> dict`, with these keys:
  - `intent` and `confidence`.
  - `probabilities`: a list of (class, p) sorted by p, descending, or None.
  - `tau` and `best_score`.
  - `retrieval`: one entry per source, in order, `{chunk_id, title, score, passes_tau}`.
    `passes_tau = tau is not None and score >= tau`.
  - `guard`: `result.reason` if it is a GUARDS key; `"none"` when the mode is `llm`, or when the mode is
    `extractive` because the backend is extractive or the answer fell back; otherwise the reason.
  - `guard_text`: `GUARDS.get(guard, guard)`.
- `decision_markdown(result, probabilities=None) -> str` is a compact Markdown block. It holds the guard sentence, the
  intent with confidence (2 dp), a probability table if available, and a table of retrieved chunks with their score
  (2 dp) against τ (2 dp). Use neutral wording only.

## `src/tradelens/intent_models.py`
- `IntentClassifier.probabilities(text) -> dict[class, float]` gives the softmax of one forward pass, with the
  calibrated rule's temperature if `self.rule` is set. Don't change `predict`.

## `src/tradelens/corpus_map.py` (new) and config
- Config: `corpus_map: {path: artifacts/corpus_map.parquet, seed: 42, n_neighbors: 15, min_dist: 0.1, metric: cosine}`.
- `build_map(chunks_df, embeddings, cfg) -> DataFrame[chunk_id, doc_id, title, source, x, y]`.
  - Keep only rows where `ask.chunk_is_authorized(doc_id)` is true, so sealed `-TEST` cards are dropped. Filter the
    embeddings with the same mask.
  - Fit `umap.UMAP(n_components=2, random_state=seed, n_neighbors=min(n_neighbors, n-1), min_dist, metric)`.
  - Sort by chunk_id, reset the index, and use float64 x and y.
- `place_query(map_df, hits) -> (x, y) | None` is the score-weighted mean of the coordinates of the hits whose
  chunk_id is in the map. Return None if there are none.
- `map_figure(map_df, hits) -> matplotlib Figure`:
  - all chunks as small points coloured by `source`, with a legend;
  - retrieved neighbours ringed;
  - the query as a star at `place_query`, when it isn't None;
  - axis labels "UMAP 1" and "UMAP 2", and the caption "query placed at the score-weighted mean of its retrieved
    passages";
  - close nothing global, and use the Agg-safe API (`matplotlib.figure.Figure`).

## `scripts/build_corpus_map.py` (new)
- Read `retrieval.chunks_path` and the FAISS index (`retrieval.index_path`). Get the embeddings in index order with
  `index.reconstruct_n(0, index.ntotal)`, which must match the chunks order; assert the lengths are equal.
- Write `corpus_map.path` and a provenance JSON next to it with config hash, git commit and seed.

## `scripts/build_space.py`
- Add `cfg["corpus_map"]["path"]` to `prepared`. `check_no_sealed_rows` already checks parquet files.

## `src/tradelens/app_ui.py`
- `ask_handler` is unchanged: same 5 outputs.
- New `explain_outputs(result, probabilities, map_df) -> (markdown, figure_or_None)`. It returns
  `explain.decision_markdown(...)`, plus `corpus_map.map_figure(map_df, result.sources)` when `map_df` is not None.
- In `_ask_tab`, add `gr.Accordion("How it decided", open=False)` with a Markdown, and
  `gr.Accordion("Corpus map", open=False)` with a `gr.Plot`. Fill both in the same `on_ask` call.
  - Get the result once, then build the existing 5 outputs from it, so the pipeline isn't called twice. A small
    private helper that both `ask_handler` and `on_ask` use is fine.
  - Probabilities come from `pipeline.probabilities(question)` if `_AppPipeline` has it: the cached classifier's
    `probabilities` if available, else None. Any error there gives None, never a failed answer.
  - The map loads once (cached) from `corpus_map.path`. If the file is missing, the plot stays empty.

Done = `.venv/bin/python -m pytest -q -m "not slow"` passes and `.venv/bin/ruff check .` is clean. Don't run the build
scripts. Don't commit.
