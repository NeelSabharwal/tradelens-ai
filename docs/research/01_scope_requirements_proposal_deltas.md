# 01 · Scope, requirements and proposal deltas

TradeLens AI: Market Regime & Trading Pattern Research Assistant
AIDAMS Business Data Science group project (Prof. Hassan Amraoui). Research date: 23 Nov 2026.

Status tags used in all four docs:
- **[V] Verified**: checked today against a primary source (file, official page, repository).
- **[A] Assumed**: believed true, not checked today. Check before relying on it.
- **[R] Recommendation**: our design choice.
- **[Q] Open question**: needs an answer from Atul, the team or the professor.

No numerical result in these docs is a project result. Nothing has been run yet.

---

## 1. What the brief actually requires [V]

Source: `Group_Project_Brief.pdf` (project files).

| Requirement | Exact wording / value | How TradeLens meets it |
|---|---|---|
| Group | 4 to 5 people | Proposal lists 4 members (Neel Sabharwal, Marius Rang, Ylias Guetari, Fabrice Afopa). Atul builds everything. |
| RAG data | "At least 30 documents, in any language" | 39 shareable documents in the register (doc 02), plus abstract-only extras. |
| RAG test | "A test set of 20 questions with the expected answer, including 5 with no answer in the documents" | 26 questions: 19 answerable, 7 unanswerable (doc 04). |
| Fine-tuning data | "At least 300 labelled examples, at least 3 categories" | Target 750 examples, 6 intent classes (doc 03 §4, §6). |
| Fine-tuning test | "A held-out test set never used for training; compare with the base model and a plain prompt" | Held-out synthetic test + hand-written hard set; baselines: majority, keyword rules, TF-IDF+LogReg, zero-shot Qwen plain prompt, fine-tuned DistilBERT. |
| Demo | "a small Gradio app hosted on a Hugging Face Space (free, public)" | Gradio on a **ZeroGPU** Space (see §4, this changed recently). |
| Professor's own test | "I will test it myself with a few inputs of my own, including one with no answer in your data. Build for that." | Two refusal layers: classifier `out_of_scope` + retrieval-score threshold. |
| Code | "a Colab notebook or a small repository that runs from top to bottom and reproduces your results, with the data or a link to it" | GitHub repo + `make all`-style pipeline + a Colab notebook that calls it. |
| Report | "5 pages maximum, PDF": need and why RAG/FT, what was built, results with numbers, working and failing examples and why, next steps, note on AI tools | Template outline in doc 04 §6. |
| Grading | "A modest assistant that works on my inputs, is measured honestly and whose failures you understand gets a good grade." | Design rule for everything below. |
| Rules | No personal data, no scraping of sites that forbid it, data shareable with the professor | All sources are licensed for this (doc 02). |

## 2. Dates [Q]

- The brief says proposal "by Friday 21 November" and final "by Monday 15 December". In 2026, 21 Nov is a Saturday and 15 Dec is a Tuesday. The brief probably reuses 2025 dates.
- Atul's prompt says Tuesday 15 Dec 2026, 11:59 PM. **[Q] Confirm the real deadline on the course platform.** The roadmap (doc 04) targets **Sunday 13 Dec** as "submission-ready" so either reading is safe.
- Session 6: the brief says each group shows "what already runs, 5 minutes, not graded". **[Q] Date of Session 6.** The roadmap assumes it falls in the week of 30 Nov and aims for a working skeleton by then.

## 3. MVP scope (accepted scope cuts) [R]

**In the MVP**
1. Data: Binance spot BTCUSDT and ETHUSDT, 1-hour klines, 2021-01-01 to 2025-12-31.
2. Three patterns, computed deterministically in Python: (a) moving-average trend, (b) z-score mean reversion, (c) Donchian volatility breakout.
3. Market regimes: K-Means on 5 rolling features, scaler and centroids fit on the training period only. PCA for a 2-D picture and loadings.
4. Backtests and event studies with costs, against buy-and-hold and no-signal baselines, chronological train/validation/test.
5. RAG over the source register with citations and refusal.
6. Fine-tuned DistilBERT intent classifier that routes each question to a workflow (or to a refusal).
7. Gradio app with three tabs: Ask (classifier + RAG + results card), Explore patterns/regimes (precomputed tables and charts), About/limitations.

**Optional extensions (only if the MVP is done by ~6 Dec)**
- Taker-buy imbalance and volume-spike analysis (the data already has the fields, so the cost is low).
- HDBSCAN as a comparison to K-Means.
- UMAP visualisation.
- LoRA fine-tune of the LLM (not needed; the brief's fine-tuning requirement is met by the classifier).

**Out of scope**
- Live market data, order execution, price forecasts, investment advice.
- Order-book or tick data (aggTrades is available but not needed).
- Paid anything.

## 4. Hard constraints and what they mean in practice

| Constraint | Practical consequence |
|---|---|
| €0 budget [V user rule] | No PRO, no paid inference, no paid GPU, no card on file. |
| HF free tier changed in 2026 [V] | Official HF docs (spaces-overview, spaces-gpus, read 23 Nov 2026): "Gradio and Docker Spaces run on compute and require a paid plan to create". CPU Basic is still listed as 2 vCPU / 16 GB / free, but *creating* a new Gradio Space on it needs PRO. "Free personal accounts in good standing (verified email, account older than 30 days) can host up to 2 ZeroGPU Spaces for free." **So the demo goes on a ZeroGPU Gradio Space.** Details and fallbacks in doc 03 §8. |
| Professor tests unauthenticated or logged in [V] | ZeroGPU daily GPU quota per visitor: 2 min (anonymous), 5 min (free account), 40 min (PRO). A 1.5B-model answer takes a few seconds of GPU [A], so the professor gets dozens of answers. When quota runs out the app must still answer (extractive mode, doc 03 §5.7). |
| Numbers must not come from the LLM [user rule] | All metrics are computed offline in Python and stored as tables; the LLM only explains numbers it is given, and the UI shows the table itself. |
| No profitability claims without out-of-sample evidence [user rule] | Every reported metric is labelled train/validation/test; the test period is evaluated once. |

## 5. Deltas from the submitted proposal (21 Nov 2026)

Atul said the team need not follow the proposal strictly. Report these openly in the final report.

| # | Proposal said | Now | Why |
|---|---|---|---|
| D1 | Data period 2024–2025, ~35,000 hourly observations | 2021-01-01 to 2025-12-31, ~87,600 hourly rows (2 assets × 5 years × 8,760) [R] | Two years gives too few regimes for clustering and leaves almost nothing for a clean test year. Five years covers the 2021 bull, the 2022 bear (LUNA, FTX), 2023 recovery, 2024 ETF rally and 2025. |
| D2 | Four categories: momentum/trend, mean reversion, volatility/regimes, volume/order flow | Six classes: the same four + `backtest_methodology` (general how-to-test questions) + `out_of_scope` (price forecasts, advice, unrelated) [R] | Makes the classifier do a real job: it routes questions *and* triggers refusals such as the proposal's own Input 3 ("What exact price will ETH reach next Tuesday at 14:00?"). Without a methodology class, "What is a Sharpe ratio?" would be forced into a pattern class. |
| D3 | "Order flow" analysis | Taker-buy ratio and relative volume only, as an optional extension [R] | 1h klines carry taker-buy volume but not order-book data. Calling it "order flow" would overclaim. The `volume_orderflow` class still routes to the volume tab and RAG sources. |
| D4 | Candidate sources: "open QuantConnect research materials" | QuantConnect docs + research notebooks (Apache-2.0), Wikipedia (CC BY-SA 4.0), CC-BY arXiv papers, Binance data docs [V] | QuantConnect alone is too code-heavy to give 30 good prose documents (checked: many pages are API reference). |
| D5 | "Who does what" split across 4 people | Atul builds everything [user] | The report still lists the 4 members. **[Q]** Decide how to describe contributions honestly in the report's AI-usage/contribution note. |
| D6 | Implied free CPU Space | ZeroGPU Space [V] | HF policy change (see §4). |

The proposal's three example inputs remain valid acceptance tests (doc 04, tests P1–P3).

## 6. Open questions for Atul

1. [Q] Real final deadline (Mon 14 vs Tue 15 Dec)?
2. [Q] **Which teammate has a Hugging Face account older than 30 days with a verified email?** Atul has no account, and a new one only qualifies for free ZeroGPU hosting after 30 days (around 23 Dec, after the deadline). Plan A is a Space on a teammate's account (doc 03 §8.2–8.4). Ask the team today; ask the professor by 25 Nov if nobody qualifies.
3. [Q] Does any teammate already own a Gradio Space created before mid-2026 on CPU Basic? Existing Spaces keep running (forum reports, not official), and pushing new code to an existing Space is not "creating" one. This is the strongest fallback.
4. [Q] What is "Astra"? These docs are written so any coding agent (Claude Code or another) can follow them. If Astra is a specific tool with its own instruction file format, copy `CLAUDE.md` into that format.
5. [Q] Should the professor be told about the HF policy change? Recommended: one line in the report and in the README ("hosted on ZeroGPU because new free CPU Gradio Spaces now require PRO").
