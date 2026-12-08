# TASKS — TradeLens AI

Planned 4 Dec 2026 against SPEC §13 (deadline mode). Status: `todo` · `in-progress` · `done` · `blocked` (see `coord/QUESTIONS.md`).
Tier: `critical` (CLAUDE.md "Critical areas", data integrity, core logic) or `routine`. Owner tasks are marked **(owner)** and are not run by agents.

## M1 Setup, data pipeline, ZeroGPU smoke test — target Sat 5 Dec — branch `feat/m1-setup`

| ID | Task | ACs | Tier | Status | Notes |
|---|---|---|---|---|---|
| T1.1 | Skeleton: `pyproject.toml`, pinned `requirements*.txt`, `Makefile` (setup/test/lint/data/smoke), `.gitignore`, `configs/config.yaml`, config loader + provenance (config hash, git commit), `notes/ai_log.md`, `.claude/settings.json` | AC1.1, AC1.2, AC1.11 | routine | done | config.yaml split dates are protected once committed |
| T1.2 | CI: `.github/workflows/ci.yml` (pytest + ruff on every PR, fixtures only, no `FREEZE`) | AC1.1 | routine | done | |
| T1.3 | Downloader: URL builder, `.CHECKSUM` verify, skip-if-present, retry/backoff | AC1.3, AC1.4 | critical | done | |
| T1.4 | Dataset build: 12-col parse, ms/µs normalisation, dedup, hourly reindex with `missing`, shared BTC/ETH index, `split` column, parquet + provenance | AC1.5, AC1.6, AC1.7 | critical | done | |
| T1.5 | Data-quality checks + `reports/data_quality.md`, non-zero exit on failure unless logged exception in config | AC1.8 | critical | done | |
| T1.6 | `data/processed/DATA_LICENSE.md` + string test | AC1.9 | critical | done | |
| T1.7 | `space_smoke/` ZeroGPU-ready smoke app (backend switch, optional `spaces`, MiniLM + 10-doc FAISS, Qwen) + CI import test | AC1.10 | routine | done | |
| T1.8 | `.github/workflows/deploy-space.yml`, `workflow_dispatch` only | AC1.10, AC7.2 | routine | done | owner runs it |
| T1.9 | Run `make data` for real: download 2020-12 → 2025-12, build parquet, quality report | AC1.7, AC1.8 | critical | done | |
| T1.10 | **(owner)** Space + scoped token + `HF_TOKEN` secret | AC1.12 | — | done | done 4 Dec per owner |
| T1.11 | **(owner)** Run deploy workflow with `space_smoke`; check logged-out answer with `gpu`; check `--share` link from a phone | AC1.10 manual | — | in-progress | 2026-12-04 owner deploy: Space up with `Backend: gpu`, `HAS_SPACES: True`, model loaded, but "What is look-ahead bias?" from a logged-out browser returned mode `extractive` (generate() raised; error swallowed). Fix PR `fix/smoke-llm-error` shows `LLM error: <type>: <msg>` and logs the traceback; redeploy and read the error to diagnose. |

## M2 Features, patterns, backtest engine, baselines (train/val) — target Sun 6 Dec — branch `feat/m2-quant`, PR #4

| ID | Task | ACs | Tier | Status |
|---|---|---|---|---|
| T2.1 | Test-split guard (`FREEZE`) used by every results/eval entry point | AC2.10 | critical | done |
| T2.2 | Backward-looking features + shifting / future-poison leakage tests | AC2.1, AC2.2 | critical | done |
| T2.3 | Patterns P1/P2/P3 + missing-bar flat rule, toy-series tests | AC2.4, AC2.5 | critical | done |
| T2.4 | Backtest engine: next-bar positions, costs, metrics (8,760 h) | AC2.3, AC2.6 | critical | done |
| T2.5 | Baselines: buy-and-hold, flat, 1,000 random-timing, Sharpe percentile | AC2.7 | critical | done |
| T2.6 | Event study: onsets, h ∈ {1,4,24}, NW + block bootstrap p-values | AC2.8 | critical | done | Q2 B (owner, 5 Dec): bootstrap in 24-hour blocks of the hourly forward returns |
| T2.7 | Parameter selection on val Sharpe only (cannot read test) | AC2.9 | critical | done |
| T2.8 | `make results` train/val tables, provenance, byte-identical rerun | AC2.11 | critical | done |
| T2.9 | **(owner)** 15 intent seeds per class (or review agent draft) | AC4.2 input | — | done | agent draft: `data/intents/seeds.proposed.csv` (see `SEEDS_PROPOSED.md`) |

## M3 RAG corpus, chunks, index, retrieval on dev — target Mon 7 Dec — branch `feat/m3-rag`

| ID | Task | ACs | Tier | Status |
|---|---|---|---|---|
| T3.1 | Corpus builder from doc 02 §B2 register (pinned versions), licence allow-list, manifest + sha256, LX* never shipped, Wikipedia UA + 1 s delay | AC3.1, AC3.2, AC3.8 | critical | done | `corpus.py` (Codex) + blob-less clones, arXiv front matter dropped, email guard (Claude); real build 40/40 docs |
| T3.2 | Cleaning + chunking (~160 w, 30 overlap, ≤ 256 word-pieces) + metadata | AC3.3, AC3.4 | routine | done | `chunking.py` (Codex); 11 tests incl. real MiniLM tokenizer |
| T3.3 | TL-METHOD and TL-DATA documents | AC3.5 | routine | done | `docs/project/`; indexed by `build_chunks` (test) |
| T3.4 | MiniLM + FAISS index; retrieval eval (Hit@4, MRR) on dev / 3-question fixture; BM25+RRF if < 80 % | AC3.6 | routine | done | `index.py`, `rag_eval.py` (Codex); 688 chunks; provisional dev Hit@4 10/10, MRR 0.95 on the *proposed* dev set → no BM25 needed; official `make eval-dev` after T3.6 |
| T3.5 | `eval/rag_test.yaml` verbatim copy (one time) + FREEZE read guard | AC3.7 | critical | done | copy + sha256 lock; `rag_eval.load_test_questions` = FREEZE guard first, then sha256 check; only module naming `rag_test` |
| T3.6 | **(owner)** `eval/rag_dev.yaml` (~10–15 questions) or accept agent draft | AC3.6 input | — | done | 26 questions (19 answerable, 7 unanswerable), revised from 3 model reviews and approved by Atul on 4 Dec; `make eval-dev` still to run (needs the MiniLM download) |

## M4 Intent dataset, baselines, fine-tuned classifier — target Tue 8 Dec

| ID | Task | ACs | Tier | Status |
|---|---|---|---|---|
| T4.1 | `LABELING.md` (6 classes, positives, near-misses, tie-breaks) | AC4.1 | routine | done |
| T4.2 | Dataset tooling: seeds → template/paraphrase/noise → MiniLM dedup → ~750 rows | AC4.2 | critical | done | 701 rows from owner seeds (481/110/110) |
| T4.3 | Group split 70/15/15 + hard-set overlap test; empty `hard.csv` header; training cannot read hard set | AC4.3, AC4.4 | critical | done (real overlap check runs at freeze, M8; it must cover the ambiguous rows too) |
| T4.4 | Baselines B0–B4 on val | AC4.5 | critical | done | val: B0 0.02, B1 0.58, B2 0.48, B3 0.48, B4 Qwen0.5B 0.62/0.51, Qwen1.5B 0.78/0.87 (zero/1-shot) |
| T4.5 | Fine-tune script/notebook (3 seeds), predict + fallback rule + latency | AC4.6, AC4.7 | critical | done | laptop CPU, 3 seeds: val macro-F1 0.649 ± 0.027, OOS recall 0.68 ± 0.16; latency 10.6 ms median (4 threads); weights git-ignored |
| T4.6 | Data-size curve, per-class F1, confusion matrix on val | AC4.8 | routine | done | curve 55/156/481 rows; FT collapses below ~150 rows; per-class F1 + confusion in `artifacts/intents/` |
| T4.7 | **(owner)** Write `data/intents/hard.csv` (60 rows) after generator freeze | AC4.4 | — | done | owner's team, 5 Dec: 156 rows (26/class) + 12 ambiguous rows in `hard_ambiguous.csv`, scored either-label |

## M5 Regimes and results cards — target Wed 9 Dec

| ID | Task | ACs | Tier | Status |
|---|---|---|---|---|
| T5.1 | Regime features f1–f5 + leakage tests | AC5.1 | critical | done |
| T5.2 | Train-only winsorise/scaler/K-Means, predict-only on val/test | AC5.2, AC5.3 | critical | done |
| T5.3 | K selection table K = 2…8 + rule | AC5.4 | critical | done | K = 2 (only K passing the 12 h run gate) |
| T5.4 | Centroids, names, PCA plot, per-regime strategy table with bootstrap CI | AC5.5 | critical | done | names, PCA, shares, per-regime tables (train/val; test after freeze) |
| T5.5 | `cards.py` TL-RESULTS cards from tables only + forbidden-wording test | AC5.6, AC5.7 | critical | done | 8 cards (P1–P3 + regimes × train/val); test cards after freeze |

## M6 Ask pipeline and Gradio app (local) — target Wed 9 Dec

| ID | Task | ACs | Tier | Status |
|---|---|---|---|---|
| T6.1 | Refusal layers 1 (classifier) and 2 (τ, chosen on dev) | AC6.1, AC6.2 | critical | done | τ = 0.5225 on dev (BA 0.876); Q4 open (pattern intents vs τ) |
| T6.2 | Prompt, greedy decoding, citation + number post-check, extractive fallback | AC6.3, AC6.4, AC6.5 | critical | done | Qwen rarely cites → mostly extractive; Q3 open (reminder line) |
| T6.3 | Card attachment rules per intent | AC6.6 | critical | done | val cards until freeze; cards also indexed |
| T6.4 | Gradio app: 3 tabs, examples, badge, sources table, footer, backend switch | AC6.7 | routine | done | `make app`, `make app-extractive`, `make app-share` |
| T6.5 | No-network test for app modules | AC6.8 | routine | done | |
| T6.6 | **(owner)** Run P1–P3 + 3 unanswerable locally | AC6.9 | — | todo |

## M7 Deployment pack — target Thu 10 Dec (deploy needs owner)

| ID | Task | ACs | Tier | Status |
|---|---|---|---|---|
| T7.1 | Self-contained `app/` (requirements with `torch==2.13.0` for ZeroGPU, see DECISIONS 2026-12-04; Space README front-matter, artifacts) + CI smoke with `extractive` | AC7.1 | routine | done |
| T7.2 | CPU Basic 2 vCPU timing check; slow-LLM button if > 60 s | AC7.1b | routine | done |
| T7.3 | Extend `deploy-space.yml` to push `app/` (still manual dispatch) | AC7.2 | routine | done |
| T7.4 | README: reproduce, run locally/`--share`, licences, demo link, hosting line | AC7.4 | routine | done |
| T7.5 | **(owner)** Approve + run deploy; check logged-out | AC7.3 | — | in progress | deployed 5 Dec (3B, LLM (gpu) verified logged-in); logged-out check open |

## M8 Frozen evaluation and report inputs — after owner "freeze", target Fri 11 Dec

| ID | Task | ACs | Tier | Status |
|---|---|---|---|---|
| T8.1 | One-time test runner with run log + re-run refusal | AC8.1 | critical | done (tooling; run after freeze) |
| T8.2 | Quant test tables | AC8.2 | critical | blocked (freeze) | runner `run_test_eval.py quant` ready |
| T8.3 | RAG test run + grading sheet + citation/R1–R5 checks | AC8.3 | critical | blocked (freeze) | runner `run_test_eval.py rag` ready |
| T8.4 | Classifier T1–T8 table | AC8.4 | critical | blocked (freeze) | runner `run_test_eval.py classifier` ready |
| T8.5 | Ablations (offline) | AC8.5 | routine | done | dev: k 2/4/6 × τ on/off; 0.5B/1.5B (+3B) generation; dev questions per owner Q7 |
| T8.6 | `notebooks/reproduce.ipynb` + `reports/tables/` + met/missed table | AC8.6–AC8.8 | critical | done (tooling; test rows after freeze; Colab check by owner) |
| T8.7 | **(owner)** "freeze" answer, grading, T8 error labels, report | AC8.1, AC8.3, AC8.4 | — | todo | Report written by the team; out of Claude's scope (owner, 5 Dec 2026). |

## Pre-freeze extensions (owner, 5 Dec 2026; targets SPEC §1.1)

| ID | Task | Target | Tier | Status |
|---|---|---|---|---|
| EXT-F1 | LLM paraphrases (local Qwen2.5-7B via Ollama) + hard negatives, class weights, longer learning curve | — | critical | done (PR pending review) |
| EXT-M4 | Score the sealed outsider sets (macro-F1, OOS recall, either-label accuracy) | E1 | critical | done (#25) |
| EXT-F2 | Model comparison table: DistilBERT vs MiniLM+LR vs SetFit vs DeBERTa-v3-small, 3 seeds | — | routine | done (#31) |
| EXT-F3 | Reliability diagram, temperature scaling, OOS threshold on val | E2 | critical | done (#32); F3b rule built, off by default (owner) |
| EXT-R1 | BM25 + dense fusion, cross-encoder reranker behind a config switch; τ re-picked on dev | E3 | critical | done (#26) |
| EXT-Q1 | Regression layer: ridge/lasso next-24 h volatility vs persistence; logistic next-hour direction AUC | E4, E5 | critical | done (#28) |
| EXT-Q2 | Regimes v2: PCA scree/loadings, K-Means vs GMM vs Ward vs HDBSCAN, silhouette, DB, bootstrap ARI | E6 | critical | done (#29) |
| EXT-R4 | Sealed red-team set scaffold (owner writes rows) + scorer | E7 | critical | done (#27, #30) |
| EXT-M1 | Wilson / bootstrap CIs and McNemar in the frozen report | — | critical | in progress (#32) |
| EXT-T | SPEC §1.1 targets E1–E7 + `targets.py` rows per item | E1–E7 | critical | done (SPEC); rows land with each item |
| EXT-C1 | Compare route: "compare the patterns" questions answered by the engine (S31), AC6.13 | — | critical | done (PR pending) |
| EXT-S1 | Query spelling fix ("Interpreted as") + "which strategy works best" on the compare route | — | critical | done (PR pending) |

