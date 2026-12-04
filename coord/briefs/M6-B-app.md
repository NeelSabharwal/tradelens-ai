# Brief — M6-B Gradio app (T6.4–T6.5; Tier: routine UI, but keep the CRITICAL refusal/no-network rules)

Read first: SPEC §3 (flows), §4 (screens + footer), §5 (backends, launch modes, owner ZeroGPU decision), AC6.7–AC6.8;
doc 03 §7; `space_smoke/app.py` (ZeroGPU pattern); `src/tradelens/ask.py` + `llm.py` (M6-A, done). Tests that define
done: `tests/test_app.py` (read fully — it fixes names and signatures).

## Files in scope
- New `src/tradelens/app_ui.py` (UI; no torch/transformers/faiss/sentence_transformers imported at module import).
- New `app/app.py`: thin entry point. Adds the repo `src/` to `sys.path` when present (M7 will vendor it), resolves the
  backend with `llm.backend_setting` / `resolve_backend`, builds components, and launches. `--share` flag; host
  `127.0.0.1` locally, default on a Space. Launch only under `if __name__ == "__main__"`; importing the module with
  `TRADELENS_LLM_BACKEND=extractive` must not import torch/transformers/sentence_transformers/faiss.
- New `scripts/build_app_data.py` → `artifacts/app/equity.parquet` (committed): for each selected strategy
  (`selection.json`) and split in train/val, the equity curve of the strategy (base cost) and buy-and-hold, resampled to
  daily (last value), columns `pattern, symbol, params_id, split, time (UTC), strategy, buy_and_hold`. Reuse the M2
  engine (`guard.load_klines`, `patterns`, `backtest`) exactly as `results.py` computes the headline backtest, so the
  last equity value matches `backtests.parquet` `cum_return` (+1) at the base cost. Train/val only (guard).
- `Makefile`: `app` (config backend, default cpu), `app-extractive`, `app-share`, `app-data`. Keep the smoke targets.

## Out of scope
`tests/`, `configs/`, `ask.py`/`llm.py` behaviour (call them; small additive helpers OK), `space_smoke/`, deploy files.

## UI (`build_demo(cfg, pipeline=None, backend=None, classifier_name=None) -> gr.Blocks`)
- `analytics_enabled=False`. Three tabs: **Ask TradeLens**, **Patterns & regimes**, **About & limits**. `FOOTER`
  (exact SPEC §4 text) as a Markdown at the bottom of every tab.
- Ask tab: question box, ~8 `EXAMPLES` (must include P1, P2, P3 from doc 04 §4 verbatim, one more forecast/advice
  request and `UNANSWERABLE_EXAMPLE` — an in-domain question the corpus cannot answer), answer Markdown, mode badge,
  intent + confidence, sources table, attached cards (Markdown/code block). A line naming the backend and classifier.
- `ask_handler(question, pipeline) -> (answer_md, badge, intent_text, sources_df, cards_md)`: badge via
  `mode_badge(mode, backend)` → "LLM (cpu)"/"LLM (gpu)"/"Extractive"/"Refused"; `intent_text` like
  "mean_reversion (0.90)"; sources columns `ID, Title, Source, Licence, Link, Score` (score rounded 3); cards_md the card
  texts plus, when a val card is shown, the note that val figures are in-sample for parameter selection. Any exception →
  a generic friendly message, badge "Extractive" (or "Refused"), full traceback only to stderr; never exception text.
- When no pipeline is injected, build it lazily on the first question (so `build_demo` never downloads a model):
  - cpu/extractive: `ask.Pipeline(cfg, *make_classifier, make_retriever(cfg), make_generate(...))`.
  - gpu (ZeroGPU): load the classifier, MiniLM and Qwen to `cuda` at module level in `app/app.py` (only in the gpu
    branch, like the smoke app); wrap ONE function that runs `pipeline.stage(question)` in `spaces.GPU(duration=
    llm.gpu_duration_s)` when `spaces` is importable; `finish` runs in the main process. If the GPU call raises (quota,
    timeout), fall back to a pipeline with `KeywordBaseline` + `llm.keyword_retrieve` + no generator + `tau=None`.
- Patterns tab: dropdowns asset (config symbols), pattern (P1–P3 with names), split (`split_choices()` → train, val;
  test only when FREEZE=1). `patterns_view(symbol, pattern, split, cfg) -> (metrics_df, costs_df, equity_df,
  regimes_df, note_md)`; uses the val-selected params. metrics columns `Metric, Strategy, Buy-and-hold` (Sharpe,
  Cumulative return, Max drawdown, Trades, Exposure, plus random-timing Sharpe percentile); costs one row per
  `results.cost_levels(cfg)` (`Cost (bps per side), Sharpe, Cumulative return`); equity from `artifacts/app/equity.parquet`
  (`time, Strategy, Buy-and-hold`) shown with `gr.LinePlot`; regimes table from per_regime (`Regime, Hours, Mean hourly
  return (bps), 95 % CI (bps), Buy-and-hold (bps)`); the PCA image `artifacts/regimes/pca.png`. note_md names params,
  costs, period and says val figures are in-sample for parameter selection and the 2025 test split is the out-of-sample
  check, run once after the freeze. Test split → `guard.check_splits` (raises without FREEZE).
- About tab: data licence credit (Binance Vision, CC BY-NC-SA 4.0, non-commercial), `sources_licence_table(cfg)` from
  the corpus manifest (`ID, Title, Source, Licence, Link`), "Not investment advice", known failure modes (classifier
  errors, retrieval misses, small LLM, extractive fallback, val in-sample), repo link https://github.com/NeelSabharwal/tradelens-ai.
- No forecast/advice/profitability wording anywhere (the repo wording test scans `app/`).
- No visitor logging (no personal data): do not write questions to files or logs.

## Done
`.venv/bin/python -m pytest -q -m "not slow"` passes, `.venv/bin/ruff check .` clean (format only touched files).
Run `make app-data`. Smoke-launch `TRADELENS_LLM_BACKEND=extractive` on 127.0.0.1 in the background, fetch `/` with
curl once (200), stop it. Do not commit. Report files, outputs.
