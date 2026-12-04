# Brief — M6-A ask pipeline (T6.1–T6.3; Tier: CRITICAL)

Read first: `coord/SPEC.md` §3 (Ask flow), §5 (LLM backends, owner ZeroGPU decision), AC6.1–AC6.6;
`docs/research/03_architecture_methods_deployment.md` §4, §5.5–§5.8; `space_smoke/app.py` (the PR #6 ZeroGPU pattern:
`resolve_backend`, `cuda_available` without touching torch on ZeroGPU, keyword retrieval fallback, `gpu_pipeline`).
Tests that define done: `tests/test_ask.py` (read it fully — it fixes names and signatures).

## Files in scope
- New `src/tradelens/ask.py` — pure Python + pandas, **must not import torch, transformers, sentence_transformers or faiss**
  (not even indirectly at import time).
- New `src/tradelens/llm.py` — backends and real components; heavy imports only inside functions.
- New `scripts/choose_tau.py`; writes `eval/results/tau_dev.json`. Makefile target `tau`.
- `src/tradelens/cards.py`: the `Split:` line becomes `Split: val (in-sample: parameters were selected on this split)` for
  val, `Split: test (out-of-sample)` for test, unchanged for train. Then rebuild cards with `make cards` (artifacts are
  committed; reruns must stay byte-identical).

## Out of scope
- `tests/`, `configs/` (I add config keys), `eval/rag_test.yaml`, `data/intents/hard.csv`, the app UI (M6-B).
- Do not run anything on the test split or `eval/rag_test.yaml`.

## `ask.py`
- Constants: `REFUSAL_OOS` = "TradeLens analyses historical BTC/ETH hourly data and cites research sources. It cannot
  forecast prices or give trading advice."; `NOT_FOUND` = "I couldn't find this in the TradeLens sources.";
  `DONT_KNOW` = "I don't have that information in the TradeLens sources."; `EXTRACTIVE_HEADER` = "Generation is
  unavailable right now; here are the most relevant passages:"; `VOLUME_NOTE` = a sentence saying order-flow analysis is
  limited to the kline taker-buy fields (no order book or trade-level data).
- `Pipeline(cfg, classify, retrieve, generate=None, tau=<cfg retrieval.tau>)`. `classify(text) -> (label, prob)`;
  `retrieve(text, k) -> list[dict]` (chunk row fields + `score`, descending); `generate(prompt) -> str` or None
  (= extractive backend). `tau=None` disables layer 2 but still requires best score > 0 (keyword fallback).
- `stage(question) -> Stage` (a frozen/plain dataclass of plain picklable values: question, intent, confidence, hits,
  card ids + texts, raw LLM text or None, refusal kind, flags). It runs: classify → layer 1 (`out_of_scope` and
  prob ≥ `ask.refuse_p`: stop, no retrieval, no LLM) → retrieve k = `retrieval.k` → layer 2 (best < τ: stop) → cards by
  intent → prompt → generate. A generate exception is caught inside `stage` (record that it failed, never its text).
  This is the function the app will wrap in one `@spaces.GPU` call on ZeroGPU.
- `finish(stage) -> AskResult` (pure post-processing in the main process). `AskResult`: mode (`llm`/`extractive`/
  `refused`), intent, confidence, answer, sources (rows `id`=doc_id, title, source, licence, url, score), cards (ordered
  dict id → text), reason (short internal code, never exception text), best_score, tau.
  - Layer 2 refusal text: `NOT_FOUND` + best score and τ, both `:.2f` (e.g. "Best score 0.21 < threshold 0.35.").
  - Raw == `DONT_KNOW` (after strip) → mode `refused`, answer `DONT_KNOW`.
  - Citations `[ID]`: remove any not in retrieved doc_ids ∪ attached card ids; none valid left → extractive.
  - Numbers: strip citation brackets, then every number token (use the `NUM` regex style of `tests/test_cards.py`) must
    appear verbatim as a token in the attached card texts or the retrieved chunk texts; else extractive.
  - Forbidden wording (`cards.forbidden_phrases`) in the answer → extractive.
  - Extractive: `EXTRACTIVE_HEADER`, then the top `ask.extractive_passages` hits, each its first
    `ask.extractive_sentences` sentences followed by `[doc_id]`, then the attached card texts.
  - `volume_orderflow` answers (any mode except refusals) end with `VOLUME_NOTE`.
- `answer(question) = finish(stage(question))`; empty question → refused with a short prompt to type a question.
- `cards_for_intent(intent, cfg)`: momentum_trend → P1 + REGIMES, mean_reversion → P2, volatility_regime → P3 + REGIMES,
  others → none; ids `TL-RESULTS-<X>-<SPLIT>` with `ask.card_split`, checked with `guard.check_splits` (test needs FREEZE).
- `build_prompt(question, hits, cards)`: exactly doc 03 §5.6 (SYSTEM text verbatim, then "Context:", blocks
  `[doc_id] (title, source)` + text — one block per retrieved chunk in rank order — then the card texts (each already
  starts with its `[ID] (...)` line), then `Question: ...`). Return one string; `llm` applies the chat template.
- `choose_tau(answerable_scores, unanswerable_scores) -> dict`: candidates = midpoints between consecutive sorted unique
  scores; maximise balanced accuracy (answerable kept if score ≥ τ, unanswerable refused if < τ); ties → smallest τ.
  Return tau, balanced_accuracy, answerable_kept, unanswerable_refused, candidates table.

## `llm.py`
- `backend_setting(cfg, env)`: env `TRADELENS_LLM_BACKEND` > `"auto"` when `SPACES_ZERO_GPU` is truthy > `cfg llm.backend`.
- `resolve_backend(setting, cuda_available, zero_gpu)` as in the smoke app; `cuda_available(env)` returns False on
  ZeroGPU without touching torch.
- `generation_kwargs(cfg) == {"do_sample": False, "max_new_tokens": cfg llm.max_new_tokens}`.
- `make_generate(cfg, backend, device)` → None for extractive; else lazily loads Qwen (`cpu_model`/`gpu_model`), chat
  template with the prompt as one user message (match the smoke app), greedy.
- `make_retriever(cfg, device="cpu")` → `retrieve(text, k)` using `index.load(path, chunks_digest(chunks))` +
  `index.Retriever` + MiniLM (`models.embedding`), returning chunk dicts with `score`.
- `keyword_retrieve(chunks_df, question, k)` (no torch): word-overlap score like the smoke app, chunk dicts with score.
- `make_classifier(cfg)` → `(classify, name)`: the fine-tuned DistilBERT from `classifier.model_dir` when present and
  `check_checkpoint_meta` passes (name "fine-tuned DistilBERT"), else `KeywordBaseline` with prob 1.0 (name "keyword
  rules"). Set torch threads to `classifier.inference_threads` when loading.

## `scripts/choose_tau.py`
Reads `eval/results/retrieval_dev.json` (`per_question[].top_score`, `answerable`) — dev only — runs `choose_tau`,
writes `eval/results/tau_dev.json` with `source: "eval/rag_dev.yaml"`, the dev file sha256, the candidate table,
provenance (config hash, git commit). Print the chosen τ. Run it; I will copy τ into the config.

## Done
`.venv/bin/python -m pytest -q -m "not slow"` passes except `test_config_tau_matches_dev_artifact` (needs my config
edit), `.venv/bin/ruff check .` clean (format only files you touched). Do not commit. Report changed files, τ, tests.
