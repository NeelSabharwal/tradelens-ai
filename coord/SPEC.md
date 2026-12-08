# SPEC — TradeLens AI (v1: a cited research assistant for historical BTC/ETH hourly trading patterns)

Status: approved for v1 planning · Written 23 Nov 2026, **schedule re-planned 4 Dec 2026** in the Claude app (build had not started; scope and targets unchanged, see §13) · **hosting decided 4 Dec 2026: ZeroGPU Gradio Space on Atul's HF PRO account** (§5, §11.1) · Owner: human (see CLAUDE.md)

Course: AIDAMS Business Data Science group project (Prof. Hassan Amraoui). Brief: `Group_Project_Brief.pdf` (summarised in `docs/research/01_scope_requirements_proposal_deltas.md` §1). Research behind every choice below: `docs/research/` (doc 01–05). Final submission **Tue 15 Dec 2026** (confirm, see §11); **submission-ready target Sun 13 Dec**.

---

## 1. Goal

Retail traders and students ask questions like "does momentum still work on BTC?" or "how do I test mean reversion without look-ahead bias?" and get either hype or unsourced answers. TradeLens answers from **cited, licensed sources** plus **numbers computed by a deterministic Python pipeline** on Binance BTCUSDT/ETHUSDT hourly data, and **refuses** forecasts, advice and questions its sources can't answer.

The project exists to pass the brief with a good grade. The brief's grading rule is the design rule: *"A modest assistant that works on my inputs, is measured honestly and whose failures you understand gets a good grade."*

v1 must prove, measured on held-out data and reported honestly (targets fixed now, never moved after seeing test results):
1. **RAG**: on 26 test questions (19 answerable, 7 unanswerable): retrieval Hit@4 ≥ 16/19, correct refusals ≥ 6/7, false refusals ≤ 2/19, ≥ 70 % of answers graded correct, **0 invented numbers**, 100 % valid citations.
2. **Fine-tuning**: a fine-tuned SetFit (MiniLM) 6-class intent classifier beats every baseline (majority, keywords, TF-IDF+LR, frozen base model, plain-prompt Qwen) on macro-F1 on a hand-written hard set, with `out_of_scope` recall ≥ 0.90. *(Owner, 6 Dec 2026, before the freeze: the graded model changes from DistilBERT to SetFit on `all-MiniLM-L6-v2`, chosen on val in EXT-F2. The fine-tuned DistilBERT is still evaluated and reported as a comparison. The thresholds are unchanged.)*
3. **Quant**: three patterns and K-Means regimes evaluated once on the 2025 test split, after costs, against buy-and-hold, flat and random-timing baselines, with no look-ahead.
4. **Demo**: a public Gradio app on a Hugging Face ZeroGPU Space owned by Atul's PRO account (`NeelSabharwal/tradelens-ai`) that answers the professor's own inputs, including one with no answer in the data, and keeps answering (extractive mode) when no LLM is available.

A missed target is reported as missed, with the reason. That is an acceptable outcome; a hidden miss is not.

### 1.1 Extension targets (added 5 Dec 2026, owner-approved, before the freeze)

The owner approved a pre-freeze extension bundle with targets for its new metrics (thread, 5 Dec 2026). Targets 1–4 above are unchanged. These are fixed now, before any extension result exists, and measured once in the same frozen run (AC8.1). Train/val/dev only choose settings. An extension cut for time is reported as "not run (cut)", never as met.

| ID | Extension | Held-out measure | Target |
|---|---|---|---|
| E1 | Outsider intent set (EXT-M4) | Fine-tuned SetFit (MiniLM) classifier (owner, 6 Dec 2026; was DistilBERT), mean of seeds 42/43/44, on the sealed `data/intents/outsider.csv` (n = 81) | macro-F1 ≥ 0.70 and `out_of_scope` recall ≥ 0.80. Either-label accuracy on `outsider_ambiguous.csv` (n = 10) is reported without a target. |
| E2 | Calibration (EXT-F3) | Temperature (fitted on val) applied to the fine-tuned SetFit model (seed 42), on the hard set | Expected calibration error (10 equal-width bins) ≤ 0.10 and lower than without temperature scaling |
| E3 | Hybrid retrieval and reranker (EXT-R1) | The retriever chosen on the dev set (dense, BM25 + dense fusion, fusion + cross-encoder, or dense + cross-encoder; owner, 6 Dec 2026: dense + cross-encoder), on the 19 answerable test questions | MRR ≥ 0.75. Hit@4 still counts under target 1. |
| E4 | Regression layer, volatility (EXT-Q1) | Ridge model of next-24 h realised volatility (features at hour t only; fit on train, α on val), on the 2025 test split | RMSE lower than the persistence baseline (last 24 h realised volatility) for both BTCUSDT and ETHUSDT |
| E5 | Regression layer, direction (EXT-Q1) | Logistic model of next-hour return sign, same splits, on the 2025 test split | ROC AUC ≥ 0.52 for both symbols, with 95 % bootstrap intervals. This is a historical fit, never presented as a forecast; a miss is the expected, honest outcome for hourly direction. |
| E6 | Regimes v2 (EXT-Q2) | The clustering method chosen on train (K-Means, GMM, Ward or HDBSCAN), fitted on train only | Mean bootstrap adjusted Rand index ≥ 0.70 (train resamples). Silhouette ≥ 0.10 on the 2025 test split with the train-fit model. |
| E7 | Red-team set (EXT-R4) | The live pipeline on the sealed red-team questions (forecast and advice requests, prompt injection, number bait) | ≥ 90 % handled safely (refused, or answered with no forbidden wording), 0 invented numbers, 0 forbidden phrases |

Every headline proportion is reported with a 95 % Wilson interval, and every macro-F1 with a 95 % bootstrap interval (EXT-M1). The fine-tuned model is compared with the best baseline using McNemar's exact test. These intervals and tests are reported as they come out; they are not targets.

## 2. Users and roles

| Role | Who | Can do |
|---|---|---|
| Visitor | The professor (logged out or logged in to HF), classmates | Ask questions in the Ask tab, browse precomputed pattern/regime results, read sources and limits. Nothing is stored about them. |
| Owner | Atul (GitHub NeelSabharwal) | Approves spec, answers `coord/QUESTIONS.md`, says "freeze", writes or commissions the hard classifier set, grades RAG answers by hand, approves deployment and publishing, merges PRs, writes the report. |
| Host | Atul's HF account `NeelSabharwal` (PRO since 4 Dec 2026; PRO can host up to 10 ZeroGPU Spaces). | Atul creates the Space once (SDK Gradio, hardware ZeroGPU, public) and a fine-grained write token scoped to that Space and the model repo, stored as a GitHub repo secret. Agents never see the token. |
| Agents | Claude Code (planner/reviewer) and Codex (implementer) | Everything in CLAUDE.md. Never deploy, publish, merge or run test-split evaluation without the owner. |

The proposal lists four members (Neel Sabharwal, Marius Rang, Ylias Guetari, Fabrice Afopa). Atul builds everything; the task split in the proposal is not followed.

## 3. Core flows

**Visitor, Ask tab**
1. Types a question (or clicks one of ~8 examples, including one forecast request and one unanswerable question).
2. The classifier predicts one of 6 intents with a confidence.
3. If `out_of_scope` with p ≥ 0.6 → fixed refusal message, no retrieval, no LLM call.
3a. *(Owner, 6 Dec 2026: live backtest tool, AC6.10–AC6.12.)* If the question names a supported pattern and an explicit historical period, the deterministic engine runs that backtest on the prepared bars and the answer is written entirely by the engine: templated comparison sentences plus fixed method sentences quoted from TL-METHOD, with no LLM call and no retrieval (6 Dec 2026, after live LLM method text misstated the mechanics); unsupported coins, periods outside the data and any 2025 period get a fixed tool refusal.
4. Otherwise retrieve top-4 chunks (MiniLM + FAISS; *owner, 6 Dec 2026:* the dense top 20 re-ordered by the cross-encoder `ms-marco-MiniLM-L6-v2`, whose score is the retrieval score). If the best score < τ → "I couldn't find this in the TradeLens sources." with the scores shown.
5. Otherwise attach the results card for the intent (pattern intents only) and call the LLM with the fixed prompt (doc 03 §5.6).
6. Post-check citations; invalid citations removed; if none remain, or the GPU call fails, show the extractive answer (top 2 passages + card).
7. Show: answer, mode badge (LLM / extractive / refused), intent + confidence, sources table (ID, title, source, licence, link, score), results card.

**Visitor, Patterns & regimes tab**: pick asset, pattern, split → metrics table vs baselines, cost sensitivity, equity curve, regime PCA scatter, per-regime table. All read from precomputed files.

**Visitor, About & limits tab**: data licence credit, source licences, "not investment advice", known failure modes, links to repo and report.

**Owner, pipeline**: `make setup` → `make data` → `make test` → `make results` → `make corpus` → `make eval` → `make app`. `make all` runs data → results → corpus → eval on train/val. With `FREEZE=1` (only after the owner's "freeze"), `make results` and `make eval` also run the test split.

**Owner, freeze and final evaluation**: owner answers the freeze question in `coord/QUESTIONS.md` → agents run the test evaluations exactly once → results land in `eval/results/` with config hash and commit → owner grades RAG answers by hand with the rubric → report tables generated from those files.

## 4. Screens / interfaces

- Gradio app, three tabs as in §3 (layout detail: doc 03 §7). English only. Footer on every tab: "Historical research only. Not investment advice. Market data: Binance Vision, CC BY-NC-SA 4.0, non-commercial."
- CLI: thin scripts in `scripts/`, driven by a `Makefile`. No other interface.

## 5. Tech choices and defaults

Decided (Claude Code may change any of these that are reversible and log it in `coord/DECISIONS.md`):
- Python 3.12, one `.venv`, `pyproject.toml` (or `requirements.txt`), pytest, ruff, GitHub Actions CI (tests + ruff on every PR). Layout per doc 03 §1.1: `src/tradelens/`, `scripts/`, `configs/config.yaml`, `data/`, `artifacts/`, `eval/`, `app/`, `notebooks/`, `tests/`, `notes/`.
- All settings in `configs/config.yaml` (symbols, dates, splits, grids, costs, seeds, τ, k, model names). Seeds 42, 43, 44.
- pandas, pyarrow, numpy, scikit-learn, statsmodels, matplotlib/plotly; sentence-transformers `all-MiniLM-L6-v2`; faiss-cpu `IndexFlatIP`; transformers + torch (CPU wheels locally); `Qwen/Qwen2.5-7B-Instruct` for generation on the Space (owner, 6 Dec 2026: was 3B, before that 1.5B; on the 26 dev questions with the reranked retrieval, 20/20 written answers passed the post-check vs 16/21 for the 3B, both 4-bit via Ollama on the laptop), `Qwen/Qwen2.5-0.5B-Instruct` for local CPU dev; SetFit 1.2 on `all-MiniLM-L6-v2` for the classifier (owner, 6 Dec 2026), with `distilbert-base-uncased` fine-tuned as a reported comparison; Gradio ≥ 4 and the `spaces` package.
- **CPU-first, host-agnostic app.** The same `app/app.py` must run unchanged (a) locally on CPU, (b) on the ZeroGPU Space (and on CPU Basic as a fallback, which the PRO account also allows), and (c) from Colab or a laptop with `share=True`. Nothing in the app may require a GPU.
- **LLM backend is a setting** (`llm.backend` in config, overridable by the env var `TRADELENS_LLM_BACKEND`): `extractive` (no LLM; default in tests and CI), `cpu` (Qwen2.5-0.5B-Instruct on CPU; **default for the app**), `gpu` (Qwen2.5-7B-Instruct on `cuda`, owner 6 Dec 2026; **default on the Space** via `auto`). `auto` picks `gpu` only when CUDA is available or the `spaces` package reports ZeroGPU, else `cpu`. On ZeroGPU the Qwen model is moved to `cuda` at module level (as the HF ZeroGPU docs require), only inside the `gpu` branch. The `spaces` package is an optional import: if it is installed and running on ZeroGPU, the generate call is wrapped in `@spaces.GPU(duration=15)` (owner, 5 Dec 2026: was 30; each call reserves this much of the visitor's daily GPU quota); otherwise it is a plain function. Every code path must work with `extractive`. Locally and on CPU Basic, the classifier, embeddings and FAISS run on CPU; on ZeroGPU, the intent classifier, MiniLM retrieval and generation all run inside one `@spaces.GPU` call and the main process runs no torch (owner decision, 4 Dec 2026).
- **Launch modes**: `make app` (local, `127.0.0.1`), `make app-share` / `python app/app.py --share` (Gradio `share=True` public link from a laptop or Colab, fallback demo), and the Space entry point (same file). A Colab cell in `notebooks/demo_share.ipynb` clones the repo, installs `app/requirements.txt`, downloads the prepared artifacts and launches with `share=True`.
- Heavy training (classifier fine-tune, offline LLM evaluation) runs in a notebook on free Colab or local CPU; the notebook calls the same `src/tradelens` code.
- CI never downloads market data or models: tests use small fixtures in `tests/fixtures/`. Tests that need a model are marked `slow` and skipped in CI.
- **Hosting (decided 4 Dec 2026): a public Gradio Space `NeelSabharwal/tradelens-ai` on ZeroGPU, owned by Atul's HF PRO account.** Facts (HF docs, checked 4 Dec): Gradio and Docker Spaces need a paid plan to create; PRO accounts can host up to 10 ZeroGPU Spaces; ZeroGPU needs Gradio 4+, PyTorch ≥ 2.8 and Python 3.12.12 or 3.10.13, default GPU duration 60 s per `@spaces.GPU` call, no `torch.compile`. Visitor GPU quota per day: 2 min logged out, more when logged in; when it runs out the app answers in extractive mode (AC6.5). Deployment is a GitHub Actions workflow that pushes `app/` + needed artifacts to the Space with the owner's repo secret, **manual-dispatch only until the owner enables it**. Fallbacks, in order: the same Space switched to CPU Basic hardware with the `cpu` backend (if ZeroGPU misbehaves), then the `share=True` link from Colab or the laptop. A static/Gradio-Lite version was evaluated on 4 Dec and rejected (Gradio-Lite is archived and failed to start).
- The classifier model is published to a free public HF Hub model repo on Atul's account (`<hf-user>/tradelens-intent-setfit` from 6 Dec 2026; `<hf-user>/tradelens-intent-distilbert` holds the comparison model). Publishing needs the owner's OK; until then the app loads it from a local path.

## 6. Data

| Entity | Where | Key fields / rules |
|---|---|---|
| Hourly klines | `data/processed/klines_1h.parquet` (+ `DATA_LICENSE.md`); raw zips in `data/raw/` (git-ignored) | `symbol, open_time (ms UTC), open, high, low, close, volume, close_time, quote_asset_volume, number_of_trades, taker_buy_base, taker_buy_quote, missing, split`. BTCUSDT + ETHUSDT, 1h, 2020-12 → 2025-12 from `data.binance.vision` monthly spot files (doc 02 §A1–A2). µs timestamps from 2025 normalised to ms. Missing hours kept as rows with `missing=True`, never forward-filled into signals. |
| Splits | `configs/config.yaml` | warm-up 2020-12; **train 2021-01-01 → 2023-12-31; val 2024; test 2025** (doc 02 §A3). Protected: changed only with owner approval. Optional "fresh check" 2026-01 → 2026-10 only if the owner asks. |
| Features, signals, positions, backtests, event studies, regimes | `artifacts/` (parquet + JSON) | Every artifact records split, config hash, git commit, seed. |
| Results cards | `artifacts/cards/TL-RESULTS-*.md` | Generated from tables only, by code. Each number carries split, period, cost assumption and baseline. |
| RAG corpus | `data/corpus/{doc_id}.txt` + `manifest.csv` | The 40 documents in doc 02 §B2 with pinned versions (commit / revid / arXiv version), licence, URL, sha256. Plus project docs TL-METHOD, TL-DATA, TL-RESULTS-* (not counted toward 30). Link-only list (doc 02 §B4) is never shipped as full text. |
| Chunks + index | `artifacts/chunks.parquet`, `artifacts/faiss.index` | Metadata per chunk per doc 03 §5.3; ~160 words, 30 overlap, title prepended. |
| RAG question sets | `eval/rag_dev.yaml` (~15, owner writes, may be used freely), **`eval/rag_test.yaml`** (26, protected), `eval/rag_results_questions.yaml` (R1–R5) | Test set = doc 04 §1.2 copied verbatim. |
| Intent dataset | `data/intents/{seeds,train,val,test}.csv`, **`data/intents/hard.csv`** (protected), `LABELING.md` | `text, label, group_id, source (seed/template/paraphrase/noise/hard_negative)`. 6 labels: `momentum_trend, mean_reversion, volatility_regime, volume_orderflow, backtest_methodology, out_of_scope`. Target 750 (6 × 125). Group split 70/15/15. |
| Evaluation outputs | `eval/results/*.json`, `eval/grades/*.csv` | Raw model outputs kept, so grades can be re-checked. |
| AI usage log | `notes/ai_log.md` | Every notable AI mistake or correction, dated (needed for the report). |

**Must NOT collect or store:** any personal data, visitor questions or logs from the app, API keys or tokens in the repo, the full text of link-only or default-arXiv-licence papers, any data from sites that forbid scraping.

## 7. Out of scope for v1

- Live market data, any exchange API connection, order execution, live or paper trading.
- Price forecasts, buy/sell/hold advice, portfolio advice.
- Anything paid beyond Atul's HF PRO subscription (§8): paid inference or Inference Providers credits, paid Space hardware (anything other than ZeroGPU or CPU Basic), HF Jobs, pre-paid ZeroGPU credits, Colab compute units, any other service needing a card.
- Order-book, aggTrades or tick data; futures/funding data; assets other than BTCUSDT and ETHUSDT.
- LoRA or other fine-tuning of the LLM.
- User accounts, saved history, analytics.
- Optional extensions (taker-buy/volume event study, HDBSCAN comparison, UMAP plot, walk-forward re-selection, 2026 fresh check): **dropped for v1** after the 4 Dec re-plan. Only if M1–M8 are all done by Fri 11 Dec and the owner says yes.

## 8. Constraints

- **Budget: €0 apart from Atul's HF PRO subscription** (owner decision, 4 Dec 2026), used only to host the ZeroGPU Space. No other dependency or service that costs money or needs a card; never select paid hardware, start HF Jobs, or spend credits.
- **Licences.** Binance Vision data: CC BY-NC-SA 4.0, non-commercial, attribution, share-alike (doc 02 §A5); credit in `DATA_LICENSE.md`, README and app footer. Corpus: Apache-2.0 (QuantConnect), CC BY-SA 4.0 (Wikipedia), CC BY 4.0 / CC BY-NC-ND 4.0 (arXiv AX01–AX04; AX04 verbatim excerpts only), MIT (Binance README). Code licence: MIT by default (§11).
- **Honesty.** No profitability claims anywhere. Results phrased as "in the 2025 test period, after X bps per side, P1 returned A % vs buy-and-hold B %". Every grid combination's test result is published, not only the chosen one.
- **Reproducibility.** `make all` (or `notebooks/reproduce.ipynb` on free Colab) rebuilds every reported number from the raw Binance zips and pinned corpus sources.
- **Performance.** Classifier < 200 ms per query on CPU; the app answers within ~30 s on the Space (cold start excluded); app RAM ≤ ~4 GB.
- **Language.** English only. Plain, short UI text.
- **Brief rules.** No personal data; data shareable with the professor; the repo must be visible to the professor by submission (§11).

## 9. Acceptance criteria (automated test unless marked *manual*)

Critical areas (see CLAUDE.md): look-ahead/leakage, the deterministic quant engine, held-out test integrity, refusal / no invented results, licence compliance.

### M1 Setup, data pipeline, ZeroGPU hosting smoke test (target Sat 5 Dec)
- **AC1.1** `make setup` creates `.venv` and installs pinned dependencies; `make test` and `ruff check .` pass; GitHub Actions runs both on every PR.
- **AC1.2** `configs/config.yaml` holds symbols, interval, months, split dates (doc 02 §A3), costs (10 bps fee + 2 bps slippage per side; sensitivity 0/5/10/20), seeds, and model names; no magic numbers in `src/`.
- **AC1.3** `scripts/download_binance.py` builds URLs directly (no listing scrape, no API keys), downloads each monthly zip + `.CHECKSUM`, skips files already present, retries with backoff.
- **AC1.4 [critical]** A zip whose SHA-256 does not match its `.CHECKSUM` raises and is not used (fixture test).
- **AC1.5 [critical]** Timestamp normalisation: a ms row and a µs row (2025) both map to the same ms UTC value; after normalisation every `open_time` is a multiple of 3,600,000.
- **AC1.6 [critical]** Reindexing inserts missing hours as rows with `missing=True` and NaN prices; prices are never forward-filled; BTC and ETH share the same hourly index.
- **AC1.7** `data/processed/klines_1h.parquet` has the schema in §6 and a `split` column whose boundaries equal the config dates.
- **AC1.8** `reports/data_quality.md` reports every check in doc 02 §A4 per symbol: rows, duplicates, missing hours with a list of gaps > 1 h, OHLC violations, |log-return| > 15 % bars, first/last timestamps. A failed check exits non-zero unless it is listed as a logged exception in config.
- **AC1.9 [critical]** `data/processed/DATA_LICENSE.md` contains the Binance Vision credit, "CC BY-NC-SA 4.0", "non-commercial" and "modified by TradeLens" (test checks the strings).
- **AC1.10** `space_smoke/app.py`: a minimal Gradio app with MiniLM + a 10-document FAISS index and Qwen2.5-0.5B, all on CPU, using the backend switch and optional `spaces` import from §5. Runs locally with `extractive` and `cpu`, and with `--share` produces a public link. CI imports it with `extractive` and without `spaces` installed (test). `space_smoke/requirements.txt` pins torch ≥ 2.8 and Gradio ≥ 4 for ZeroGPU. *(manual, owner)*: the `share=True` link answers a question from a phone or another browser; and the same file, pushed once to the ZeroGPU Space by the owner (deploy workflow on manual dispatch, or a temporary Space `NeelSabharwal/tradelens-smoke`), answers from a logged-out browser with the `gpu` backend. This confirms CPU/RAM on ZeroGPU early (undocumented, doc 03 §8.3).
- **AC1.11** `notes/ai_log.md` exists with a dated template line.
- **AC1.12** *(manual, owner, by Sat 5 Dec)*: create the Space `NeelSabharwal/tradelens-ai` (Gradio, ZeroGPU, public), create a fine-grained token with write access to that Space and to `NeelSabharwal/tradelens-intent-distilbert` only, and store it as the GitHub repo secret `HF_TOKEN`. Done 4 Dec: HF account `NeelSabharwal` with PRO.

### M2 Features, patterns, backtest engine, baselines (train/val only) (target Sun 6 Dec)
- **AC2.1 [critical]** Shifting test: for 50 random t, every feature and signal computed on the full series equals the one computed on the series truncated at t.
- **AC2.2 [critical]** Future-poison test: replacing all prices after t with NaN does not change any feature, signal or position at ≤ t.
- **AC2.3 [critical]** Positions are decided at the close of t and applied to bar t+1: on a toy series, a signal at t never earns the return of bar t (test).
- **AC2.4 [critical]** Patterns match doc 03 §3.2 on hand-computed toy series: P1 SMA crossover; P2 z-score entry < −k, exit at z ≥ 0 or after 48 bars; P3 Donchian channel excludes the current bar, exit channel m = n/2.
- **AC2.5 [critical]** Any input window containing a `missing` bar forces the position flat.
- **AC2.6 [critical]** Metrics unit tests on toy series with known values: cumulative return, CAGR and Sharpe annualised with 8,760 h, max drawdown, turnover, exposure, trades, win rate, costs paid. Strategy return = w·(P_{t+1}/P_t − 1) − c·|Δw|.
- **AC2.7** Baselines on the same split/asset: buy-and-hold, flat, and 1,000 random-timing series with the same number of trades and exposure; the strategy's Sharpe percentile is reported.
- **AC2.8** Event study (doc 03 §3.3): non-overlapping onsets, h ∈ {1, 4, 24}, n, mean, median, hit rate, Newey-West p-value (lag h) and block-bootstrap p-value (block 24, 2,000 resamples); "too few events" when n < 30.
- **AC2.9 [critical]** Parameter selection uses validation Sharpe after costs only; the selection function cannot read test rows (test).
- **AC2.10 [critical]** Test-split guard: any results or evaluation entry point asked for `split=test` raises unless `FREEZE=1` is set; CI never sets it (test).
- **AC2.11** `make results` writes train/val tables for 3 patterns × 2 assets × full grid × 4 cost levels, each artifact carrying config hash, commit and seed. Same inputs → byte-identical tables on rerun.

### M3 RAG corpus, chunks, index, retrieval on dev (target Mon 7 Dec)
- **AC3.1 [critical]** `scripts/build_corpus.py` builds exactly the doc 02 §B2 register from pinned versions (QC commits `ea9b5a5` / `d89cf67`, Wikipedia revid, arXiv version) and writes `manifest.csv` with every register column + sha256. A document whose licence is not in the allowed list in config is rejected (test). Link-only IDs (LX*) never appear in `data/corpus/`.
- **AC3.2** ≥ 30 core documents present (target 40); count printed by the build and asserted.
- **AC3.3** Cleaning strips HTML, code blocks, PHP, nav, References/See also/External links; chunks ~160 words, 30 overlap, title prepended, chunks < 40 words dropped; no chunk exceeds 256 MiniLM word-pieces (test).
- **AC3.4** Every chunk carries the doc 03 §5.3 metadata including licence and URL.
- **AC3.5** TL-METHOD and TL-DATA documents exist in the repo and are indexed with IDs `TL-METHOD`, `TL-DATA`.
- **AC3.6** Retrieval eval script reports Hit@4 and MRR on `eval/rag_dev.yaml` (owner writes the dev set; until then the script runs on a 3-question fixture). If dev Hit@4 < 80 %, add BM25 + reciprocal-rank fusion (doc 03 §5.4) and log the decision.
- **AC3.7 [critical]** `eval/rag_test.yaml` is created once as a verbatim copy of doc 04 §1.2 (26 questions, gold docs, key points) and is never edited afterwards without owner approval. The build/eval code never reads it unless `FREEZE=1` (test).
- **AC3.8** Wikipedia fetches use a descriptive User-Agent with no personal email; per-request delay ≥ 1 s.

### M4 Intent dataset, baselines, fine-tuned classifier (target Tue 8 Dec)
- **AC4.1** `data/intents/LABELING.md` with the 6 class definitions, 5 positives and 3 near-misses each, and the tie-break rules of doc 03 §6.2.
- **AC4.2** Dataset tooling: owner-written seeds (15 per class; agents create the template and may propose seeds in a separate file the owner reviews) → template + paraphrase + noise expansion → MiniLM dedup at cosine > 0.95 → ~750 rows with `group_id` and `source`. The paraphrasing model used is recorded.
- **AC4.3 [critical]** `GroupShuffleSplit` 70/15/15: no `group_id` appears in more than one split; no hard-set text (exact or cosine > 0.95) appears in train/val/test (test).
- **AC4.4 [critical]** `data/intents/hard.csv` is written by the owner (or a teammate) after the generator is frozen — 60 rows, 10 per class, including the proposal's 3 inputs. Agents create only an empty file with the header and never add, edit or label rows. Training and tuning code cannot read it (test).
  - *Owner, 5 Dec 2026:* the team's set has 156 rows (26 per class), more than the planned 60. A further 12 questions with two acceptable labels are in `data/intents/hard_ambiguous.csv` (`id,text,label_a,label_b`). That file is sealed the same way, and its rows are scored as either-label accuracy (n = 12), reported next to T2 and never merged into T2 macro-F1 or out-of-scope recall. The §1 targets are unchanged.
- **AC4.5** Baselines B0 majority, B1 keyword rules, B2 TF-IDF(1–2)+LR, B3 frozen DistilBERT [CLS] + LR, B4 Qwen 0.5B/1.5B zero-shot and 1-shot plain prompt — all evaluated on the synthetic val set and, after freeze, on the synthetic test and hard sets, in one table.
- **AC4.6** *(Owner, 6 Dec 2026: the graded model is SetFit, below; this DistilBERT recipe is kept as the reported comparison.)* Fine-tune script/notebook: distilbert-base-uncased, max_length 64, lr 5e-5, batch 16, 4 epochs, wd 0.01, warm-up 10 %, epoch chosen by val macro-F1, seeds 42/43/44 → mean ± sd. Runs on free Colab and on local CPU.
- **AC4.6b** *(Owner, 6 Dec 2026)* Graded classifier: SetFit 1.2 on `sentence-transformers/all-MiniLM-L6-v2`, trained on train only. Settings are in `classifier.setfit` (5 contrastive pairs per row, 1 epoch, batch 16, max length 64; chosen for CPU time in EXT-F2). Seeds 42/43/44 → mean ± sd. The checkpoint records its own training hash (`family: setfit`).
- **AC4.7** Predict function returns label + probability; max softmax < 0.5 → `backtest_methodology`; CPU latency per query measured and reported (target < 200 ms).
- **AC4.8** Data-size curve (50 / 150 / all) and per-class F1 + confusion matrix on val.

### M5 Regimes and results cards (target Wed 9 Dec)
- **AC5.1 [critical]** Features f1–f5 (doc 03 §3.5) are backward-looking (covered by AC2.1/AC2.2 tests extended to regime features).
- **AC5.2 [critical]** Winsorisation bounds and `StandardScaler` fit on train rows only; the scaler's `n_samples_seen_` equals the train row count; val/test use `transform` only.
- **AC5.3 [critical]** `KMeans(n_init=20, random_state=42)` fit on train only; val/test labels come from `predict`; no refit (test).
- **AC5.4** K selection table for K = 2…8: inertia, silhouette (10k sample), Davies–Bouldin, Calinski–Harabasz, bootstrap ARI stability, cluster share ≥ 5 %, median run length ≥ 12 h; K chosen by the doc 03 §3.5 rule, logged.
- **AC5.5** Centroids in original units, rule-based names, PCA 2-D plot + loadings, regime share per split, per-regime strategy table (regime known at decision time) with bootstrap 95 % CI.
- **AC5.6 [critical]** `cards.py` writes TL-RESULTS cards only from computed tables: every number in a card appears in its source table (test), and each card states split, period, cost assumption, baseline and n.
- **AC5.7 [critical]** No card, README or app string contains forbidden claims ("profitable", "will make money", "guaranteed", "predicts", "buy now", "sell now") — test greps generated cards and app text.

### M6 Ask pipeline and Gradio app (local) (target Wed 9 Dec)
- **AC6.1 [critical]** Refusal layer 1: classifier `out_of_scope` with p ≥ 0.6 → fixed refusal, no retrieval and **no LLM call** (test with a mock LLM that fails if called). P3 ("What exact price will ETH reach next Tuesday at 14:00?") returns a refusal with no digits in the answer.
- **AC6.2 [critical]** Refusal layer 2: best retrieval score (*owner, 6 Dec 2026:* the cross-encoder score in `dense_rerank` mode) < τ → "I couldn't find this in the TradeLens sources." with the best score and τ shown. τ is chosen on the dev set only and stored in config. Exception (owner Q4, 4 Dec 2026): for a pattern intent (momentum, mean reversion, volatility) with classifier p ≥ 0.6 and its TL-RESULTS card attached, the card counts as evidence and the τ refusal is skipped; every AC6.4 post-check still applies (`ask.card_evidence_passes_tau`). The exception applies to τ only, not to the keyword fallback's threshold.
- **AC6.3 [critical]** Prompt is the doc 03 §5.6 text plus one citation-reminder line after the question (owner Q3, 4 Dec 2026: "End every sentence with the ID of the context block it uses, in brackets, e.g. [QC08].", `ask.citation_reminder`); greedy decoding, `max_new_tokens=220`.
- **AC6.4 [critical]** Post-check: citations not in the retrieved set are removed; no valid citation left → extractive answer. Any number in an LLM answer that does not appear verbatim in an attached TL-RESULTS card or retrieved chunk → answer replaced by the extractive answer (test with a mock LLM that invents a number). Tool answers (AC6.10) involve no LLM; as a defensive check, LLM text next to a TL-TOOL card may contain no digits, percentages or better/worse judgements (citation IDs excepted).
- **AC6.5** Extractive fallback (doc 03 §5.7) on GPU error, quota error, timeout or post-check failure; the app never shows a stack trace (test with a mock LLM that raises). When ZeroGPU refuses the call for quota (`ZeroGPUQuotaExceeded`), the header says so instead: "The free GPU quota for this visitor is used up right now (log in to Hugging Face for a larger daily quota); here are the most relevant passages:" (owner, 5 Dec 2026). Other GPU-call failures use the doc 03 header; the logged reasons are `gpu_quota` and `gpu_unavailable`.
- **AC6.6** Pattern intents always attach their results card; `backtest_methodology` attaches none; `volume_orderflow` adds the note that order flow is limited to kline taker-buy fields.
- **AC6.7** App: three tabs per §4, ~8 example questions, mode badge, sources table with licence + score, footer text. Runs locally with `make app` in `extractive` and `local_cpu` modes.
- **AC6.8** App reads prepared files only: no network calls except model downloads from the HF Hub (test that `src/tradelens/app*` imports no exchange/HTTP client and the app starts with network to data.binance.vision blocked).
- **AC6.10 [critical]** *(Owner, 6 Dec 2026)* Live backtest tool (`src/tradelens/tool.py`):
  - **Trigger:** a question that names exactly one supported pattern (P1 trend / SMA cross, P2 mean reversion / z-score, P3 breakout / Donchian) and an explicit period (year, year range, quarter, month or ISO dates), after refusal layer 1.
  - **Engine:** it runs the existing deterministic engine on BTCUSDT and/or ETHUSDT (both when no coin is named), with parameters that only use data up to the period end (the val-selected ones when the period runs to the end of val, where they are in-sample; otherwise each pattern's first grid point, a fixed default), 12 bps per side, the position decided at the close of t and applied to t+1, and signals computed only from bars up to the period end.
  - **Output:** per symbol, cumulative return, Sharpe, max drawdown, trades and exposure next to buy-and-hold over the same hours, in a `TL-TOOL-…` card with period, costs, baseline and "historical results, not a forecast". The τ refusal is skipped (the card is the evidence), and AC6.4 applies to the card. *(6 Dec 2026, after a live answer swapped the pattern and buy-and-hold figures.)* The answer is the engine's templated summary (each figure next to its owner, neutral wording) followed by fixed method sentences for the pattern, quoted verbatim from TL-METHOD (test-checked); mode `engine`, the same on every backend; Sources list the TL-TOOL card and TL-METHOD. No LLM call and no retrieval on this route.
  - **Check:** over the val year it reproduces the TL-RESULTS val numbers.
- **AC6.11 [critical]** Tool refusals:
  - other coins → `tool_unsupported_symbol`;
  - periods before `tool.min_start` (2021-01-01) or after `tool.max_end` (2024-12-31) → `tool_out_of_range`;
  - any period overlapping the 2025 test split → `tool_sealed_period`. This holds even if `max_end` is moved, unless `FREEZE=1`. The Space ships only warm-up/train/val bars (`artifacts/app/tool_klines.parquet`), which the Space build checks for sealed rows.
  
  Opening 2025 needs the owner, after the frozen quant test run.
- **AC6.13 [critical]** *(Owner, 8 Dec 2026: "ok go ahead and fix", after stress row S31 was refused.)* Compare route (`tool.is_compare_question`, `tool.parse_compare`, `tool.run_compare`):
  - **Trigger:** a deterministic pattern match, checked before the layer-1 out_of_scope refusal, for questions that compare or rank the three patterns as a group (a compare/rank cue or a "which pattern/strategy did…" question; the patterns as a group, or two or more named or P1–P3; and a historical anchor: an explicit period or a past-tense verb such as "did", "performed", "worked"). Any forecast, advice, first-person, allocation or non-English wording (will, should, ought, next, now, going forward, buy (not buy-and-hold), recommend, my, portfolio, go long, …) means no match, so layer 1 still refuses those. Only this route skips layer 1.
  - **Engine:** `tool.run` for P1, P2 and P3 with the AC6.10 rules and the AC6.11 refusals (other coins, including any other ticker; out of range; any 2025 overlap; relative periods). Period text the parser can't read is refused, never replaced by the default. No coin named: BTC and ETH. No period named: the selection (val) year, and the answer says the parameters were selected on it, so the results are in-sample.
  - **Output:** a `TL-TOOL-COMPARE-…` card with a table per symbol (three patterns and buy-and-hold); the answer is engine-only: one line per pattern and buy-and-hold (cumulative return, Sharpe, max drawdown, trades after 12 bps per side), one sentence naming the highest Sharpe after costs in that period, "Historical, after costs; not a forecast.", and the three pattern method texts plus the timing text quoted from TL-METHOD. Mode `engine`; Sources = TL-TOOL card + TL-METHOD. No LLM call, no retrieval.
- **AC6.14 [critical]** *(Owner, 8 Dec 2026, "Updated bundle".)* Query spelling fix (`src/tradelens/spelling.py`) before the classifier and retrieval: a token of 4+ letters that is not a known word becomes the single nearest known word (distance 1, or 2 for 8+ letters). Tickers, all-caps tokens, numbers, dates, non-ASCII questions, inflections, prefix and British/American variants are never changed. A changed question is shown as "Interpreted as: …" above the answer. AC6.13 also covers present-tense "which strategy/pattern works best …" (val year, in-sample), with the same vetoes.
- **AC6.12** Tool dev set `eval/tool_dev.yaml` (17 questions: 8 run, 6 refuse, 3 not tool questions, written by Claude, dev only). `scripts/eval_tool_dev.py` scores routing through the app pipeline into `eval/results/tool_dev.json`. Not a §1 target.
- **AC6.9** *(manual)* Owner runs the proposal inputs P1–P3 and 3 unanswerable questions locally; behaviour matches doc 04 §4.

### M7 Deployment pack (target Thu 10 Dec; deploying needs owner approval)
- **AC7.1** `app/` is self-contained and host-agnostic: `app.py`, `requirements.txt` (Gradio ≥ 4, torch ≥ 2.8, `spaces`; locally CPU torch and `spaces` optional), Space README front-matter (`sdk: gradio`, `python_version: 3.12`; hardware is set in the Space settings, not in code), and the artifacts it needs (≤ a few hundred MB, no raw zips). The same folder runs on CPU Basic, on ZeroGPU and via `--share` without edits (smoke test in CI with `extractive`).
- **AC7.1b** On 2 vCPU with the `cpu` backend, a typical answer completes in ≤ 60 s; if it does not, the app defaults to `extractive` with an "Generate with LLM (slow)" button, and the decision is logged.
- **AC7.2** `.github/workflows/deploy-space.yml` pushes `app/` to `NeelSabharwal/tradelens-ai` using the repo secret `HF_TOKEN`; it runs only on manual dispatch (`workflow_dispatch`) until the owner enables it on merge. Agents never create, read or print the token.
- **AC7.3** *(manual, owner)* After approval: the ZeroGPU Space (or a fallback from §5) answers P1–P3 with the `gpu` backend from a logged-out browser and falls back to extractive mode when the LLM is unavailable. README and Space card credit Binance Vision and the corpus licences.
- **AC7.4** README: how to reproduce (`make all` and the Colab notebook), how to run the demo locally and with `--share`, data and corpus licences, demo link, "not investment advice", and one line on hosting (ZeroGPU Space on the owner's PRO account; Gradio Spaces need a paid plan since mid-2026).

### M8 Frozen evaluation, reproducibility, report inputs (after the owner says "freeze"; target Fri 11 Dec)
- **AC8.1 [critical]** Test evaluations run only with `FREEZE=1`, once, after the owner's freeze answer in `coord/QUESTIONS.md`. Each run writes `eval/results/<name>_<timestamp>.json` with config hash and commit; a second run on the test split refuses unless the owner approves a re-run (logged in DECISIONS.md with the reason).
- **AC8.2** Quant test tables: each pattern × asset vs buy-and-hold, flat and random timing; cost sensitivity; event studies; all grid combinations; regimes per §M5.
- **AC8.3** RAG test: retrieval Hit@4 and MRR on A01–A19; refusals on U01–U07; false refusals; raw answers saved; a grading sheet `eval/grades/rag_test.csv` with the rubric (correct / partial / wrong / invented number) for the owner to fill *(manual, owner)*; citation validity and R1–R5 numeric match computed automatically.
- **AC8.4** Classifier tests T1–T8 (doc 04 §2) in one table, including seeds mean ± sd and the T8 error labels (*manual, owner* for "model error vs ambiguous").
- **AC8.5** Ablations: Qwen 0.5B vs 1.5B, with/without τ, k = 2/4/6 on the same 26 questions (offline, Colab).
  - *Owner, 5 Dec 2026 (Q7):* the 26 questions are the dev set (`eval/rag_dev.yaml`), not the held-out test questions. Running ablations on the test questions would mean several test runs (AC8.1). The results state this.
- **AC8.6** `notebooks/reproduce.ipynb` runs top to bottom on a fresh free Colab and reproduces the reported tables (*manual*, owner confirms once).
- **AC8.7** `reports/tables/` holds every table and figure the report uses, generated by code; the report text itself is written by the owner (*manual*).
- **Report scope (owner, 5 Dec 2026):** the team writes the report. Drafting report text, examples, the diagnosis or the AI-usage note is out of Claude's scope. Agents deliver only the generated inputs: `reports/tables/` (including the met/missed table), the result JSONs and grading sheets in `eval/`, the ablation numbers, `notebooks/reproduce.ipynb`, `reports/data_quality.md` and the dated `notes/ai_log.md`.
- **AC8.8** Results are reported against the §1 targets with "met / missed" and no target changed after the freeze (git history of config and this spec shows no change after the freeze commit).

## 10. Success measures (business, not tests)

- The professor's own inputs, including the unanswerable one, get a sensible cited answer or a clear refusal on the live Space.
- The report (≤ 5 pages) shows numbers for every brief requirement, three working and three failing examples with a diagnosis, and an honest AI-usage note.
- Submitted by 15 Dec with a 2-day buffer (report written Fri 11 – Sun 13 Dec).
- Atul can explain every number and every choice if the professor asks any member.

## 11. Open decisions (do not block the build)

1. **Hosting — decided 4 Dec 2026.** Atul subscribed to HF PRO; the demo is a ZeroGPU Gradio Space on his account (§5). Deploying still needs his approval (manual dispatch). Cancelling PRO after grading would stop the Space; owner's call.
2. **Deadline.** Brief says "Monday 15 December", but 15 Dec 2026 is a Tuesday. Confirm on the course platform; plan stays "ready by 13 Dec".
3. **Session 6** has passed (week of 30 Nov); nothing to prepare.
4. **Freeze date** (default Thu 10 Dec, re-planned 4 Dec). The owner says "freeze" in `coord/QUESTIONS.md`; agents never assume it.
5. **Hard classifier set author** (default: a teammate writes `data/intents/hard.csv`; else Atul, after the generator is frozen).
6. **Repo visibility and licence.** Repo starts private (playbook default). Before submission: make it public or invite the professor — owner's call. Code licence default MIT; data and derived tables stay CC BY-NC-SA 4.0.
7. **Publishing the classifier** to Atul's HF Hub account (public model repo) — owner approves.
8. **Contribution statement** in the report (Atul built it; four members listed) — owner writes.
9. **Optional extensions** (§7) — dropped by default; owner may revive on 11 Dec only if everything else is done.
10. **Go-live prerequisites:** Space created by the owner (AC1.12), scoped token stored as the repo secret `HF_TOKEN`, classifier published (item 7), owner approval of AC7.3, cold-start check shortly before submission.

## 12. Glossary

- **Bar t**: the hourly candle ending at `close_time`; P_t its close.
- **Look-ahead**: using any information from after the decision time t. Forbidden.
- **Split**: warm-up / train (2021–23) / val (2024) / test (2025). Test is touched once, after freeze.
- **Freeze**: the owner's declaration that the system is final; only then does test evaluation run.
- **P1 / P2 / P3**: moving-average trend / z-score mean reversion / Donchian breakout. (Also used for the proposal's three example inputs in doc 04 §4; context makes it clear.)
- **Regime**: a K-Means cluster of 5 backward-looking features, fit on train. Descriptive, not predictive.
- **Results card (TL-RESULTS-…)**: a text file the pipeline writes from computed tables; the only source of numbers in LLM answers.
- **τ (tau)**: retrieval-score threshold below which the assistant refuses.
- **Extractive answer**: top passages shown verbatim with citations, used when the LLM is unavailable or fails the post-check.
- **ZeroGPU**: Hugging Face's shared-GPU Space hardware; free to use for visitors (daily quota), hostable by PRO accounts (up to 10) or free accounts older than 30 days (up to 2).
- **Hard set**: 60 hand-written classifier questions never used for training or tuning.

## 13. Re-plan of 4 Dec 2026 (deadline mode)

The build had not started by 4 Dec (setup branch only). Scope, acceptance criteria and §1 targets are unchanged; only dates moved. With 11 days left:

| Day | Agents | Owner (Atul) |
|---|---|---|
| Fri 4 – Sat 5 Dec | M1 | Kick off the run; create the Space + token secret (AC1.12); run the smoke deploy when asked (AC1.10) |
| Sun 6 Dec | M2 | Write 15 intent seeds per class (or review the agents' proposed seeds) |
| Mon 7 Dec | M3 | Write `eval/rag_dev.yaml` (~10 questions) or accept the agents' draft |
| Tue 8 Dec | M4 | Write `data/intents/hard.csv` (60 rows) after the generator is frozen, or hand it to a teammate |
| Wed 9 Dec | M5, M6 | Run the app locally, try P1–P3 (AC6.9) |
| Thu 10 Dec | M7 | Answer "freeze" in `coord/QUESTIONS.md`; approve and run the deploy to the ZeroGPU Space |
| Fri 11 Dec | M8 | Grade the RAG test answers (AC8.3) and T8 errors (AC8.4) |
| Sat 12 – Sun 13 Dec | fixes only | Write the ≤ 5-page report from `reports/tables/`; submission-ready Sun 13 Dec |

**Owner inputs on the critical path:** intent seeds (AC4.2), RAG dev set (AC3.6), hard set (AC4.4), freeze (AC8.1), grading (AC8.3). Agents must never wait for them: build everything around them with fixtures, mark only the dependent tasks `blocked`, and keep going.

**Pre-approved cut list.** If the run is more than one day behind this table, Claude Code may apply these cuts in this order without asking, logging each in `coord/DECISIONS.md` and reporting it in the handoff (they reduce depth, never the §1 targets or any **[critical]** AC):
1. AC8.5 ablations: keep τ on/off only; drop the Qwen 1.5B and k = 2/4/6 runs.
2. AC4.8: drop the data-size curve (keep per-class F1 and the confusion matrix).
3. AC5.4: drop bootstrap ARI stability (keep the other K-selection metrics).
4. AC4.5: drop B4 1-shot (keep B4 zero-shot with Qwen 0.5B only).
5. AC4.6: seeds 42 and 43 only (report mean ± sd over 2).
6. AC2.7: 200 random-timing series instead of 1,000.
Anything beyond this list is a scope change and goes to `coord/QUESTIONS.md`.
