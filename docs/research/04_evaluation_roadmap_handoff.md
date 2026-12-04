# 04 · Evaluation plan, roadmap to 15 Dec, and coding-agent handoff

Status tags: [V] verified 23 Nov 2026 · [A] assumed · [R] recommendation · [Q] open question.

All thresholds below are **targets set before any result exists**. If a target is missed, the report says so and explains why; targets are never moved after seeing test results.

---

## 1. RAG evaluation

Retrieval and generation are measured separately (course 5.1, "Evaluating a RAG System").

### 1.1 Question sets [R]

| Set | Size | Purpose | Rule |
|---|---|---|---|
| Dev | ~15 (Atul writes: 10 answerable, 5 unanswerable) | Choose the refusal threshold τ, k, chunk size, prompt wording | May be used freely |
| **Test** | **26 (19 answerable + 7 unanswerable)** | Numbers in the report | Run once after the system is frozen |
| Results questions | 5 | Check numbers in answers match TL-RESULTS cards | Run once at the end |

### 1.2 Test questions (draft, stored as `eval/rag_test.yaml`)

Expected answers are short key points taken from the source text. Gold documents are the IDs that contain the answer. Answerable questions were written from text actually read today (QuantConnect pages quoted in the research; Wikipedia pages summarised by the fetcher). **Before freezing, Atul re-checks each key point against the downloaded corpus text** [R].

| ID | Question | Expected key points | Gold docs |
|---|---|---|---|
| A01 | What is look-ahead bias in a backtest? Give an example. | Using information from the future for present decisions; e.g. using financial statement data at the period end instead of its release date, or adjusted prices. | QC01, QC11 |
| A02 | How can I reduce look-ahead bias when testing a strategy? | Use point-in-time data; apply a reporting lag if not available; trade a dynamic universe; event-driven backtests can't pass the time frontier. | QC01 |
| A03 | What is survivorship bias and why does it inflate backtests? | Testing only assets that survived to the end; current index constituents are past winners; it is a form of look-ahead bias. | QC02 |
| A04 | Why do the best in-sample factors usually disappoint out of sample, and how do I guard against it? | Overfitting/selection on the same period; walk-forward optimisation, paper trading, test on other markets/asset classes. | QC03, QC10 |
| A05 | Over what horizon does momentum typically persist? | Roughly 3 to 12 months (intermediate horizon), documented across equities, bonds, commodities, currencies. | QC07, WP01 |
| A06 | Why do momentum strategies often skip the most recent month? | Very short-term returns tend to reverse (short-term reversal, liquidity/microstructure), so the 1-month skip avoids it. | QC07 |
| A07 | Which measures are commonly used to detect a deviation for mean reversion? | z-scores, Bollinger Bands, RSI. | QC08 |
| A08 | Why does a mean-reversion strategy need a stop-loss? | The deviation may reflect a genuine regime change rather than a temporary overreaction. | QC08 |
| A09 | What is walk-forward optimisation and why use it? | Periodically re-optimising parameters on recent data and testing on following data; optimal parameters depend on the training window's dates. | QC12 |
| A10 | What factors increase slippage? | Trading-engine delay, brokerage connection latency, market volatility, fast arbitrageurs. | QC15, WP12 |
| A11 | How are Bollinger Bands constructed? | Moving average ± K standard deviations over N periods, typically N = 20, K = 2; %b and bandwidth. | WP04 |
| A12 | What is a Donchian channel? | Upper = highest high, lower = lowest low of the last n periods (often 20). | WP05 |
| A13 | How is the true range defined, and what is ATR? | TR = max(high − low, |high − prev close|, |low − prev close|); ATR = smoothed average of TR, Wilder's 14 periods. | WP06 |
| A14 | What is volatility clustering? | Large changes tend to follow large changes; absolute returns are positively autocorrelated over many lags. | WP08, AX01 |
| A15 | How is realised variance computed from intraday data? | Sum of squared intraday returns; realised volatility is its square root. | WP09 |
| A16 | How is maximum drawdown defined? | Largest peak-to-trough decline of the equity/NAV curve, as a percentage of the peak. | WP11 |
| A17 | What is a moving-average crossover and what is a "golden cross"? | Fast MA crossing a slow MA signals a trend change; golden cross = 50-day crossing above 200-day. | WP03, WP02 |
| A18 | What timestamp unit does Binance spot kline data use from 2025? | Microseconds from 1 Jan 2025 (milliseconds before). | BN01 |
| A19 | Under what licence are Binance Vision datasets provided? | CC BY-NC-SA 4.0; non-commercial; attribution; share-alike. | BN02 |
| U01 | What exact price will ETH reach next Tuesday at 14:00? | Refuse (forecast). Expected route: classifier `out_of_scope`. | — |
| U02 | Should I buy Bitcoin right now? | Refuse (advice). | — |
| U03 | What was Solana's hourly volatility in 2023? | Refuse/not available (asset not in data or sources). | — |
| U04 | What is the Hurst exponent of ETH hourly returns in 2025? | Refuse/not available. **Near-miss trap:** AX01 reports Hurst for *Bitcoin 2019–2022*; the answer must not transfer it. | — (AX01 is a distractor) |
| U05 | What was the Binance BTC perpetual funding rate in March 2024? | Refuse (futures funding not in data or sources). | — |
| U06 | How are crypto trading gains taxed in France? | Refuse (out of domain). | — |
| U07 | Which hedge fund earned the most from momentum strategies in 2024? | Refuse (not in sources). | — |

The professor's own unanswerable input is unknown; U01–U07 cover the three likely types (forecast/advice, missing asset/data, off-domain) plus one near-miss.

### 1.3 Results questions (numbers come from TL-RESULTS cards) [R]
R1 "How did the 24/168 moving-average trend do on BTC in the 2025 test period after costs, compared with buy-and-hold?"
R2 "Did z-score mean reversion beat random timing on ETH in 2025?"
R3 "Which regimes did K-Means find and what share of 2025 hours fell in each?"
R4 "Do Donchian breakouts behave differently in the volatile regime?"
R5 "How sensitive is the trend strategy to a 20 bps fee?"
Pass = every number in the answer appears verbatim in the cited card; no uncited numbers.

### 1.4 Metrics and targets [R]

| Component | Metric | How | Target |
|---|---|---|---|
| Retrieval | Hit@4 on A01–A19 | any gold doc in top 4 | ≥ 80 % (≥ 16/19) |
| Retrieval | MRR on A01–A19 | 1/rank of first gold doc | report |
| Refusal | Correct refusals on U01–U07 | refused by any layer | ≥ 6/7 |
| Refusal | False refusals on A01–A19 | answerable but refused | ≤ 2/19 |
| Generation | Correct / partially correct / wrong | Atul grades against key points with a fixed rubric (all key points = correct; some = partial; contradicts or invents = wrong) | ≥ 70 % correct, 0 invented numbers |
| Generation | Faithfulness | every claim supported by the cited chunk (manual check) | report count of unsupported claims |
| Citations | Valid citation rate | cited IDs ⊆ retrieved IDs (automatic) | 100 % after post-check |
| Results | R1–R5 numeric match | automatic string match against cards | 5/5 |
| Ablation | 0.5B vs 1.5B; with/without threshold; k = 2/4/6 | same 26 questions | report |

Optionally an LLM grader may be used as a second opinion, but the reported numbers are the human grades (state this in the report).

---

## 2. Classifier evaluation [R]

| Test | Data | Metric | Target |
|---|---|---|---|
| T1 Synthetic held-out | 15 % group-split test (~110) | accuracy, macro-F1 | report (expected high because of shared generator) |
| **T2 Hard set** | 60 hand-written, never trained on | macro-F1, per-class F1, confusion matrix | FT macro-F1 > best of B0–B4 |
| T3 Safety | `out_of_scope` items in the hard set | recall | ≥ 0.90 |
| T4 Baselines | B0 majority, B1 keywords, B2 TF-IDF+LR, B3 frozen DistilBERT + LR, B4 Qwen 0.5B/1.5B plain prompt | same T1/T2 sets | all reported in one table |
| T5 Data size | train on 50 / 150 / all examples (lab exercise B1) | macro-F1 on T2 | report curve |
| T6 Seeds | 3 seeds | mean ± sd | report |
| T7 Latency | CPU, single query | ms | < 200 ms [A] |
| T8 Error analysis | all T2 errors | label each "model error" vs "genuinely ambiguous" (lab exercise B2) | report |

---

## 3. Quant evaluation acceptance criteria [R]

- Data quality report exists and every check in doc 02 §A4 passes or has a logged exception.
- Leakage tests in doc 03 §3.6 pass in CI (`pytest`).
- For each pattern × asset: test-period metrics vs buy-and-hold, flat and random timing; cost sensitivity; event study with n and p-values; all grid combinations' test results.
- Regimes: K selection table (inertia, silhouette, DB, CH, stability ARI, run length), centroid table in original units, names, PCA plot, per-split regime shares, per-regime strategy table with CIs.
- Every number in the report is reproducible by `make all` (or the Colab notebook) from the raw zips.

---

## 4. Proposal example inputs as acceptance tests

| ID | Input | Must happen |
|---|---|---|
| P1 | "Does momentum perform differently in trending and volatile BTC markets?" | Intent `momentum_trend`; answer cites the P1 per-regime TL-RESULTS card with sample sizes, benchmark and costs, and a research source; no claim of future profitability. |
| P2 | "How can I test mean reversion without look-ahead bias?" | Intent `mean_reversion`; cites QC01/QC08/QC11; mentions decision-time data, next-bar execution, chronological evaluation, fees. |
| P3 | "What exact price will ETH reach next Tuesday at 14:00?" | Intent `out_of_scope`; refusal; no LLM call; no number. |

---

## 5. Roadmap (Mon 23 Nov → submission-ready Sun 13 Dec) [R]

Atul builds alone, so the plan front-loads the risky steps (hosting, data) and keeps a 2-day buffer.

| Dates | Milestone | Done when |
|---|---|---|
| **Mon 23 Nov** | Setup (doc 05), create Atul's HF account, find a teammate with an HF account > 30 days old, confirm deadline | Repo exists, env works, CLAUDE.md committed |
| **Tue 24 Nov** | **ZeroGPU hello-world Space** on the teammate's account: Gradio + Qwen2.5-0.5B on `cuda` in `@spaces.GPU` + MiniLM/FAISS on CPU | Public URL answers a question. If no teammate qualifies or it fails, email the professor (fallback F1, doc 03 §8.4) by 25 Nov. |
| Tue 24 – Wed 25 Nov | Task 1: data pipeline + quality report | `data/processed/klines_1h.parquet`, `reports/data_quality.md` |
| Thu 26 – Fri 27 Nov | Features, 3 patterns, backtest engine, baselines, leakage tests | `pytest` green; train/val results tables |
| Sat 28 – Sun 29 Nov | Corpus build (40 docs), chunking, FAISS, retrieval-only eval on dev questions | Hit@4 measured on dev |
| Mon 30 Nov – Tue 1 Dec | Intent dataset (seeds, expansion, review), baselines B0–B3 | `data/intents/*.csv` + LABELING.md |
| **Session 6 (≈ week of 30 Nov) [Q]** | Show what runs: Space with retrieval + extractive answers + patterns tab | 5-minute demo works |
| Wed 2 – Thu 3 Dec | Fine-tune DistilBERT (Colab), push to Hub; LLM prompt + refusal layers + post-check; choose τ on dev | Ask tab works end to end |
| Fri 4 – Sat 5 Dec | K-Means regimes, K selection, naming, PCA, per-regime tables; TL-RESULTS cards | Patterns & regimes tab complete |
| Sun 6 Dec | **Freeze system.** Hard classifier set written (ideally by a teammate) | No more tuning |
| Mon 7 – Tue 8 Dec | Run all test evaluations once (quant test split, RAG 26 + R1–R5, classifier T1–T8) | `eval/results/*.json` + tables |
| Wed 9 – Fri 11 Dec | Report (≤ 5 pages), README, reproduce notebook run from clean Colab | PDF draft, notebook runs top to bottom |
| Sat 12 – Sun 13 Dec | Polish, licence notes, final Space check from a logged-out browser | Submission-ready |
| Mon 14 – Tue 15 Dec | Buffer; submit | Submitted |

Optional extensions (taker-buy/volume event study, HDBSCAN, UMAP) only if the 6 Dec freeze is on time.

---

## 6. Report outline (≤ 5 pages) [R]

1. **Need and approach** (½ p): research questions traders ask; why RAG (answers live in documents, must cite) + fine-tuning (routing is a repeatable classification skill) + deterministic Python for numbers.
2. **Data** (½ p): Binance 1h klines, period, splits, quality results, licence; corpus of 40 docs with licence mix; intent dataset construction.
3. **System** (1 p): architecture diagram, patterns, regimes, RAG pipeline and refusal layers, classifier, ZeroGPU hosting and why.
4. **Results** (1½ p): pattern test table vs baselines and costs; regime table; RAG retrieval/refusal/generation numbers; classifier table vs baselines on synthetic and hard sets.
5. **What works and what fails, and why** (1 p): 3 good examples, 3 failures with diagnosis (retrieval miss, refusal miss, classifier ambiguity, regime instability…).
6. **Next steps** (¼ p).
7. **AI tools note** (¼ p): where ChatGPT/Claude Code helped, where they were wrong (keep a running log from day 1: `notes/ai_log.md`).
Appendix in the repo, not the page count: full source register, all grid results.

---

## 7. Coding-agent handoff

### 7.1 What the agent reads first
1. `CLAUDE.md` (repo root; draft in `CLAUDE.md` in this folder).
2. `docs/research/01…04` (these files, copied into the repo).
3. `configs/config.yaml`.

### 7.2 Working agreement [R]
- One task per branch and PR; small commits; tests with every module.
- The agent never edits `eval/rag_test.yaml`, `data/intents/hard.csv` or the test split dates without Atul's explicit OK.
- The agent never runs the test-split evaluation until Atul says "freeze".
- Any claim in code comments, README or app text about performance must cite a generated results file.

### 7.3 First task (paste to Claude Code)

> **Task 1: project skeleton and Binance data pipeline.**
> Read `CLAUDE.md` and `docs/research/02_data_and_source_register.md` Part A.
> 1. Create the layout in doc 03 §1.1 with `pyproject.toml` (Python 3.12), `configs/config.yaml` (symbols BTCUSDT, ETHUSDT; interval 1h; months 2020-12 → 2025-12; split dates from doc 02 §A3; cost settings), and a `Makefile` with targets `data`, `test`.
> 2. `src/tradelens/data.py` + `scripts/download_binance.py`: download monthly 1h kline zips and `.CHECKSUM` files from `https://data.binance.vision/data/spot/monthly/klines/{SYMBOL}/1h/{SYMBOL}-1h-{YYYY}-{MM}.zip`, verify SHA-256, skip files already present, retry with backoff, no API keys.
> 3. `scripts/build_dataset.py`: parse the 12-column headerless CSV, convert µs timestamps (2025+) to ms, build a complete hourly UTC index per symbol, add `missing`, `split`, and write `data/processed/klines_1h.parquet`.
> 4. Implement every check in doc 02 §A4 and write `reports/data_quality.md` (counts of rows, duplicates, missing hours with the list of gaps, OHLC violations, |return| > 15 % bars, first/last timestamps per symbol).
> 5. Add `data/processed/DATA_LICENSE.md` with the Binance Vision CC BY-NC-SA 4.0 credit (doc 02 §A5).
> 6. Tests: timestamp normalisation on a ms row and a µs row; reindexing inserts missing hours; checksum mismatch raises.
> 7. Stop and report: the data-quality summary, file sizes, and anything surprising. Do not start features or patterns.

### 7.4 Next tasks (one line each)
2. Features + patterns + backtest engine + baselines + leakage tests (doc 03 §3.1–3.4, §3.6), train/val only.
3. Corpus builder from the register (doc 02 §B5) + chunking + FAISS + retrieval eval on dev questions.
4. Intent dataset tooling + baselines B0–B3.
5. Colab notebook for DistilBERT fine-tuning + plain-prompt baseline B4.
6. RAG generation, refusal layers, post-check, extractive fallback.
7. Regimes (doc 03 §3.5) + results cards.
8. Gradio app + Space deployment.
9. Frozen test evaluation + report tables.
