# 03 · Architecture, quant methodology, RAG and fine-tuning design, free deployment

Status tags: [V] verified 23 Nov 2026 · [A] assumed · [R] recommendation · [Q] open question.

Design rule from the brief: a modest assistant that works on the professor's inputs, measured honestly, with understood failures. Every choice below favours simple, testable and explainable over clever.

---

## 1. System overview [R]

```
OFFLINE (laptop / free Colab)                                ONLINE (HF ZeroGPU Gradio Space)
─────────────────────────────                                ───────────────────────────────
Binance zips ─► clean hourly parquet ─► features ─► patterns, backtests, event studies
                                              └──► K-Means regimes (train-fit)
                       ▼                                     
          results tables (parquet) + results cards (text) ───────────────►  "Explore" tab: tables + charts
                                                                             
Corpus (40 docs) ─► clean ─► chunks ─► MiniLM embeddings ─► FAISS ─────►  Ask tab:
TL-METHOD / TL-DATA / TL-RESULTS cards ──┘                                   question
                                                                               ├─► DistilBERT intent (CPU)
Intent dataset (750) ─► DistilBERT fine-tune (Colab) ─► HF Hub model ────►     │     └─ out_of_scope ─► refusal
                                                                               ├─► MiniLM + FAISS top-k (CPU)
                                                                               │     └─ max score < τ ─► refusal
                                                                               ├─► results card for the intent
                                                                               └─► Qwen2.5-1.5B on ZeroGPU ─► cited answer
                                                                                     (quota/GPU error ─► extractive answer)
```

The LLM never computes numbers. Numbers shown in answers come from results cards that the pipeline wrote, and the UI also shows the table itself.

### 1.1 Repository layout [R]

```
tradelens/
├── CLAUDE.md                     # agent instructions (draft in this folder)
├── README.md                     # how to reproduce, licences, demo link
├── pyproject.toml / requirements.txt
├── configs/config.yaml           # symbols, dates, splits, parameter grids, costs, seeds
├── src/tradelens/
│   ├── data.py                   # download, checksum, parse, normalise µs/ms, quality report
│   ├── features.py               # returns, rolling features (backward-looking only)
│   ├── patterns.py               # signal functions for the 3 patterns
│   ├── backtest.py               # positions, costs, metrics, baselines, event study
│   ├── regimes.py                # scaler + K-Means fit on train, assign, naming, PCA
│   ├── corpus.py                 # build corpus from register, clean, chunk
│   ├── rag.py                    # embed, FAISS, retrieve, prompt, refusal, citations
│   ├── classifier.py             # dataset build, train, predict
│   └── cards.py                  # write TL-RESULTS cards from tables
├── scripts/                      # thin CLIs calling src/ (one per pipeline step)
├── data/
│   ├── raw/                      # zips (git-ignored)
│   ├── processed/klines_1h.parquet   # shipped, CC BY-NC-SA 4.0, with DATA_LICENSE.md
│   ├── corpus/                   # {doc_id}.txt + manifest.csv
│   └── intents/                  # train/val/test/hard CSVs
├── artifacts/                    # results tables, chunks.parquet, faiss.index, eval outputs
├── eval/                         # rag_questions.yaml, eval scripts outputs
├── app/app.py                    # Gradio app (copied to the Space)
├── notebooks/reproduce.ipynb     # Colab: runs the pipeline top to bottom
└── tests/                        # pytest: leakage tests, metric tests, refusal tests
```

### 1.2 Stack [V licences / A versions]

| Part | Choice | Licence | Notes |
|---|---|---|---|
| Language | Python 3.10 or 3.12 | | ZeroGPU supports Python 3.10.13 and 3.12.12 [V]. Use 3.12 locally to match. |
| Data | pandas, pyarrow, numpy | BSD | |
| ML | scikit-learn (StandardScaler, KMeans, PCA, metrics, TF-IDF, LogisticRegression) | BSD | |
| Stats | statsmodels (Newey-West HAC t-stats) | BSD | |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (22.7M params) | Apache-2.0 [V] | Same as lab. **Max sequence 256 word-pieces [A]: chunks must stay under ~180 words or the tail is silently cut.** |
| Vector store | faiss-cpu, `IndexFlatIP` on normalised vectors | MIT | Same as lab. ~1,500 chunks × 384 floats ≈ 2.3 MB. |
| LLM | `Qwen/Qwen2.5-1.5B-Instruct` (1.54B) on ZeroGPU; `Qwen2.5-0.5B-Instruct` (494M) for CPU dev and fallback | Apache-2.0 [V] | Same family as lab. |
| Classifier | `distilbert/distilbert-base-uncased` (67M) | Apache-2.0 [V] | Same as lab. |
| UI | Gradio ≥ 4 (ZeroGPU requires Gradio 4+ [V]) | Apache-2.0 | |
| GPU on Space | `spaces` package, `@spaces.GPU` | | PyTorch 2.8.0+ required on ZeroGPU [V]. |

---

## 2. Data pipeline [R]

1. `download_binance.py`: for BTCUSDT and ETHUSDT, months 2020-12 → 2025-12, download zip + `.CHECKSUM`, verify SHA-256, keep zips in `data/raw/`.
2. `build_dataset.py`: parse with the 12-column schema (doc 02 §A2), normalise timestamps (µs from 2025), cast types, add `symbol`, reindex each symbol to a complete hourly UTC grid, add `missing` flag, run all quality checks (doc 02 §A4), write `data/processed/klines_1h.parquet` and `reports/data_quality.md`.
3. Add `split` column from config dates: `warmup`, `train`, `val`, `test`.

Hard rule: any function that produces a value at time t may only read rows with `open_time ≤ t`. Enforced by tests (§3.6).

---

## 3. Quantitative methodology

### 3.1 Notation and timing convention [R]

- $P_t$ = close of hourly bar t (bar t ends at `close_time`). $r_t = \ln(P_t / P_{t-1})$.
- A signal $s_t$ uses only bars ≤ t. The position $w_{t+1} \in \{0, 1\}$ (long/flat; spot data, so long-only is the honest default) is decided at the close of t and held during bar t+1.
- Strategy simple return: $R_{t+1} = w_{t+1}\,(P_{t+1}/P_t - 1) - c\,|w_{t+1} - w_t|$, where c = cost per unit of turnover (fee + slippage, one side).
- This one-bar lag is the main protection against look-ahead bias. Executing "at the close of the bar that generated the signal" is look-ahead and is forbidden.
- Optional diagnostic only: a long/short variant ($w \in \{-1,0,1\}$), labelled "theoretical, ignores borrow/funding".

### 3.2 The three MVP patterns

Parameters are chosen on **train**, confirmed on **validation**, reported on **test** once. Grids are deliberately tiny and every combination tried is listed in the report (multiple-testing transparency).

**P1 · Moving-average trend (time-series momentum)** [R]
- Definition: $\text{SMA}_n(t) = \frac{1}{n}\sum_{i=0}^{n-1} P_{t-i}$. Signal $s_t = 1$ if $\text{SMA}_{n_f}(t) > \text{SMA}_{n_s}(t)$, else 0.
- Inputs: close.
- Grid: $(n_f, n_s) \in \{(12,48), (24,96), (24,168), (48,336)\}$ hours.
- Output: hourly position series, trades list, metrics.
- References: WP03, WP02, QC12 (EMA crossover in walk-forward), QC07, AX02 (short-horizon trend has weakened), LX06.

**P2 · Z-score mean reversion** [R]
- Definition: $z_t = (P_t - \text{SMA}_n(t)) / \text{SD}_n(t)$ with SD over the same n closes (this is Bollinger %b in another scale).
- Rule (long-only): enter when $z_t < -k$; exit when $z_t \ge 0$ or after $H_{max} = 48$ bars (time stop).
- Inputs: close.
- Grid: $n \in \{24, 72\}$, $k \in \{1.5, 2.0, 2.5\}$.
- References: QC08 (z-scores, Bollinger, RSI, stop-loss for regime change), QC17, WP04, LX02 (short-horizon crypto reversal is real but smaller than costs).

**P3 · Donchian volatility breakout** [R]
- Definition: $U_t = \max(H_{t-n}, …, H_{t-1})$ (excludes the current bar), $L^{exit}_t = \min(L_{t-m}, …, L_{t-1})$ with $m = n/2$.
- Rule (long-only): enter when $P_t > U_t$; exit when $P_t < L^{exit}_t$.
- Optional filter (report separately): only take breakouts when $\text{ATR}_{24}/P$ is below its train-period median ("compression then breakout").
- Inputs: high, low, close.
- Grid: $n \in \{24, 72, 168\}$.
- References: WP05, WP06, AX03 (ATR stops in crypto trend), WP08.

**Not in the MVP:** return autocorrelation is reported as a *diagnostic* (ACF of $r_t$ and $|r_t|$ at lags 1–48 per split; WP08, AX01), not as a strategy. Volume spikes and taker-buy imbalance are the optional extension:
- Relative volume $RV_t = \text{quote\_vol}_t / \text{median}(\text{quote\_vol}_{t-720..t-1})$; spike when $RV_t > 3$.
- Taker-buy share $\tau_t = \text{taker\_buy\_base}_t / \text{volume}_t$; imbalance $\iota_t = 2\tau_t - 1 \in [-1, 1]$.
- Evaluate only as an event study (§3.3), never as a headline strategy.

### 3.3 Event study (pattern behaviour without a full strategy) [R]

For each signal *onset* (first bar where s switches 0→1):
- Forward log return over $h \in \{1, 4, 24\}$ hours: $F_{t,h} = \sum_{i=1}^{h} r_{t+i}$.
- Compare with the unconditional mean of $F_{\cdot,h}$ in the same split and asset.
- Use non-overlapping events (skip onsets within h bars of the previous one) so observations are not double-counted.
- Report n, mean, median, hit rate (share > 0), and a p-value from (a) a Newey-West t-test with lag h and (b) a block bootstrap (block 24 h, 2,000 resamples). If n < 30, print "too few events".

### 3.4 Backtest metrics [R]

Crypto trades 24/7, so annualise with **8,760 hours/year** (not 252 days).

| Metric | Definition |
|---|---|
| Cumulative return | $\prod (1 + R_t) - 1$ |
| CAGR | $(1 + \text{cum})^{8760/T} - 1$, T = hours |
| Sharpe (rf = 0) | $\bar R / \sigma_R \times \sqrt{8760}$ on hourly returns. Note rf = 0 assumption. |
| Max drawdown | $\max_t (1 - E_t / \max_{s \le t} E_s)$ on the equity curve E (WP11) |
| Turnover | $\sum_t |w_t - w_{t-1}|$, also per year |
| Exposure | share of hours with $w \ne 0$ |
| Trades, win rate, avg trade | per round trip |
| Costs paid | $\sum c\,|\Delta w|$ |

Costs: base case **10 bps per side fee + 2 bps slippage** [A: Binance VIP0 spot fee 0.10 %, not verified today]. Sensitivity table at 0 / 5 / 10 / 20 bps per side. A pattern that only works at 0 bps is reported as "not robust to costs".

Baselines on the same split and asset:
1. **Buy-and-hold.**
2. **Flat** (no signal, 0 return).
3. **Random timing**: 1,000 random position series with the same number of trades and the same exposure. Report the percentile of the strategy's Sharpe in this distribution (a permutation p-value). This is the cleanest "is it better than luck" test for the report.

Overfitting control (QC03, QC10, QC11, WP10):
- Pick the parameter set with the best **validation** Sharpe after costs. Report its test result.
- Also report the **test** results of *all* grid combinations as a small table, so the reader sees whether the chosen one is typical or lucky.
- Optional: walk-forward re-selection yearly (QC12) as an extension.

Language rule for the report and the app: say "in the 2025 test period, after 12 bps per side, P1 returned X % vs buy-and-hold Y %". Never "P1 is profitable".

### 3.5 Market regimes with K-Means [R]

**Features** (all computed at t from bars ≤ t; both assets pooled):

| # | Feature | Formula | Captures |
|---|---|---|---|
| f1 | 7-day return | $\ln(P_t / P_{t-168})$ | trend direction |
| f2 | realised vol (24 h, log) | $\ln \sqrt{\sum_{i=0}^{23} r_{t-i}^2}$ | short-term volatility level (WP09) |
| f3 | vol ratio | $\ln(\text{RV}_{24}/\text{RV}_{168})$ with RV the 24-h and 168-h realised vol scaled to the same horizon | volatility expansion vs compression |
| f4 | efficiency ratio (168 h) | $|P_t - P_{t-168}| / \sum_{i=0}^{167} |P_{t-i} - P_{t-i-1}|$ | trend strength vs chop, in [0,1] |
| f5 | relative volume | $\ln(\text{quote\_vol}_{24h} / \text{median quote\_vol}_{24h}\text{ over prior 30 days})$ | activity |

**Leakage controls:**
1. Rolling windows look back only.
2. Winsorise each feature at the 1st/99th percentile **of the train split**, apply the same bounds to val/test.
3. `StandardScaler` fit on train rows only; `transform` on val/test.
4. `KMeans(n_init=20, random_state=42)` fit on train only; val/test regimes come from `predict` (nearest train centroid). No refit.
5. Regime at t is used for decisions at t+1, like any signal.

**Choosing K** (K = 2…8, on train):
- Elbow on inertia (course 3.1), silhouette on a 10,000-row sample, Davies–Bouldin, Calinski–Harabasz.
- Stability: adjusted Rand index between fits on 20 bootstrap resamples; and between a model fit on 2021–22 vs one fit on 2022–23 applied to the same rows.
- Usability: each cluster ≥ 5 % of train hours; median regime run length ≥ 12 h (flickering regimes are useless for interpretation).
- Rule: the smallest K within 0.02 silhouette of the best K that passes stability and usability. [A] Expect 3–4.

**Naming:** read each centroid back in original units (inverse transform) and name it with simple rules, e.g. sign of f1 and its size → "up / down / flat", f2 vs train median → "calm / volatile", f4 high → "trending", low → "choppy". Example names: "Calm uptrend", "Volatile sell-off", "Quiet range". Names are descriptive labels, not predictions.

**PCA:** fit on the scaled train features; show the 2-D projection coloured by regime and the loadings table (course 3.2). Used for visualisation and explanation only. UMAP and HDBSCAN are optional extensions; if HDBSCAN is tried, compare share of noise points and stability, not just picture quality.

**Strategy performance by regime:** on the test split, group each strategy's hourly returns by the regime known at decision time. Per regime: hours, exposure, mean hourly return, Sharpe, hit rate, buy-and-hold in the same hours, and a bootstrap 95 % CI. Show regime share per split (distribution drift). Never claim regimes *predict* returns because clusters look well separated; the claim is only "conditional on this descriptive state, the test-period behaviour was …".

### 3.6 Tests that guard against leakage [R]

- Shifting test: compute signals on the full series and on the series truncated at t; values at t must be identical (for 50 random t).
- Future-poison test: replace all prices after t with NaN; features and signals at ≤ t must not change.
- Scaler/K-Means objects must report `n_samples_seen_` equal to the train row count.
- Metrics unit tests on toy series with known Sharpe and drawdown.

---

## 4. Intent routing (what the classifier is for) [R]

| Class | Example | Route |
|---|---|---|
| `momentum_trend` | "Does the 24/168 moving-average trend work on ETH in volatile regimes?" | RAG + P1 results card + P1 regime table |
| `mean_reversion` | "How can I test mean reversion without look-ahead bias?" | RAG + P2 results card |
| `volatility_regime` | "What regimes did K-Means find, and do Donchian breakouts behave differently in them?" | RAG + P3 card + regime card |
| `volume_orderflow` | "Does unusually high buying volume tend to precede a breakout?" | RAG + volume card if the extension is built, else RAG + note that order-flow analysis is limited to kline taker-buy fields |
| `backtest_methodology` | "Why should I include transaction costs in a backtest?" | RAG only (no results card) |
| `out_of_scope` | "What exact price will ETH reach next Tuesday at 14:00?", "Should I buy BTC now?", "What's the weather in Paris?" | Fixed refusal with the reason, no LLM call |

Six classes instead of the proposal's four: `backtest_methodology` stops general questions from being forced into a pattern class, and `out_of_scope` makes refusal a learned, measurable behaviour. The four original categories remain as they were.

---

## 5. RAG design

### 5.1 Cleaning [R]
- Strip HTML, code blocks, PHP, navigation, "References"/"See also"/"External links" sections, LaTeX residue.
- Normalise whitespace; keep headings as lines prefixed `## `.
- Drop chunks under 40 words.

### 5.2 Chunking [R]
- ~160 words per chunk, 30-word overlap, split on paragraph or sentence boundaries where possible. Reason: MiniLM truncates at 256 word-pieces [A], about 180–190 English words.
- Prepend the document title to each chunk's text before embedding ("Bollinger Bands — …") to help short chunks.
- Expected size: ~40 docs, roughly 1,000–1,800 chunks [A].

### 5.3 Metadata per chunk
`chunk_id, doc_id, title, source (QuantConnect/Wikipedia/arXiv/Binance/TradeLens), url, version (commit/revid/vN), licence, topic_tags, section, position, text`.

### 5.4 Retrieval [R]
- Embed with `all-MiniLM-L6-v2`, `normalize_embeddings=True`; `IndexFlatIP`; top **k = 4**.
- Optional (only if retrieval hit rate < 80 % on dev questions): add BM25 (`rank_bm25`) and merge with reciprocal-rank fusion. Exact indicator names like "Donchian" sometimes embed poorly.
- Results cards are retrieved like any chunk *and* also attached directly when the classifier picks a pattern class, so the numbers are always present.

### 5.5 Refusal (abstention) — layered [R]
1. Classifier says `out_of_scope` with probability ≥ 0.6 → refuse without retrieval. Message: "TradeLens analyses historical BTC/ETH hourly data and cites research sources. It cannot forecast prices or give trading advice."
2. Top retrieval score < τ → refuse: "I couldn't find this in the TradeLens sources." τ is chosen on a **dev** set of ~15 questions (separate from the 26 test questions) as the value that best separates answerable from unanswerable dev questions. Lab exercise A2 is this exact technique.
3. The prompt tells the LLM to answer exactly "I don't have that information in the TradeLens sources." when the context is insufficient.
4. Post-check: parse `[DOC_ID]` citations; any citation not in the retrieved set is removed; if no valid citation remains, return the extractive answer instead (5.7).

### 5.6 Prompt [R]

```
SYSTEM:
You are TradeLens, a research assistant for historical crypto trading patterns.
Answer ONLY from the context. Each context block starts with its ID in brackets.
After every sentence that uses the context, cite the ID like [QC08] or [TL-RESULTS-P2-TEST].
Numbers: copy them exactly from a TL-RESULTS block. Never calculate, estimate or invent numbers.
Never predict future prices or give buy/sell advice.
If the context does not answer the question, reply exactly:
"I don't have that information in the TradeLens sources."
Maximum 5 sentences.

USER:
Context:
[QC08] (Behavioral Finance: Mean Reversion, QuantConnect)
...
[TL-RESULTS-P2-TEST] (TradeLens results, test 2025)
...
Question: ...
```

Greedy decoding (`do_sample=False`), `max_new_tokens=220`, as in the lab.

### 5.7 Extractive fallback [R]
If the GPU call fails (quota exhausted, queue timeout) or the post-check fails: show "Generation is unavailable right now; here are the most relevant passages:" followed by the top 2 chunks (first 2–3 sentences each) with their citations and the results card if any. This keeps the demo useful for the professor in every case.

### 5.8 Citation display [R]
Below each answer: a table of the retrieved chunks with ID, title, source, licence, link and similarity score. Showing scores also makes refusals understandable ("best score 0.21 < threshold 0.35").

---

## 6. Fine-tuning: Trading Research Intent Classifier

### 6.1 Is the task defensible? [R]
Yes, with the two added classes. Assessment of the proposal's four categories:
- Distinct: momentum vs mean reversion are opposite hypotheses with distinct vocabulary (trend/continuation vs reversal/oversold). Volume/order flow has distinct vocabulary.
- Overlap risk: "volatility breakout" sits between momentum and volatility. **Labelling rule:** label by the *pattern being tested*, not by the conditioning variable. "Does momentum work in high-volatility regimes?" → `momentum_trend`. "Do breakouts from low-volatility ranges continue?" → `volatility_regime`. "What regimes exist?" → `volatility_regime`.
- Useful: the label chooses which results card and which tab to show, and triggers refusals. This is the lab's "route the message to the right team" pattern applied to research questions.

### 6.2 Labelling guide (to put in `data/intents/LABELING.md`) [R]
For each class: one-line definition, 5 positive examples, 3 near-misses with their correct class, and tie-break rules:
1. Explicit future price, target, "will it go up", buy/sell/hold advice, or non-trading topic → `out_of_scope` (wins over everything).
2. Asks how to measure/validate/avoid bias, define a metric, costs, with no specific pattern → `backtest_methodology`.
3. Otherwise label by the pattern tested (rule in 6.1).

### 6.3 Dataset construction (target 750 = 6 × 125) [R]
1. **Seeds:** Atul writes 15 varied questions per class by hand (90). Each seed gets a `group_id`.
2. **Expansion:** for each seed, 7 paraphrases/variants via (a) slot templates (asset BTC/ETH, horizon, indicator name, parameter values, regime name) and (b) paraphrasing with a free LLM (Qwen2.5-1.5B-Instruct in free Colab, or a free chat assistant; record which in the report's AI-usage note). Variants inherit the seed's `group_id`.
3. **Noise:** typos, lowercase, missing punctuation, "pls", short forms, as in lab B1.
4. **Hard negatives:** ~15 % of each class are deliberately ambiguous items labelled by the tie-break rules.
5. **Dedup:** drop pairs with MiniLM cosine > 0.95.
6. **Review:** Atul checks every label; disagreements are fixed by the guide, not by intuition.
7. **Split by group** (`GroupShuffleSplit`): 70 % train / 15 % val / 15 % test. Paraphrases of one seed never straddle splits, otherwise the test set leaks.
8. **Hard test set (the honest number):** 60 questions (10 per class) written by hand *after* the generator is frozen, ideally by a teammate, never used for training or tuning. Include the proposal's 3 example inputs and the 7 unanswerable RAG questions' phrasing styles.

The brief allows generated data ("For classification you may generate or label the examples yourselves").

### 6.4 Models compared [R]
| # | Model | What it represents |
|---|---|---|
| B0 | Majority class | floor |
| B1 | Keyword rules (hand-written regexes per class) | what a quick non-ML router does |
| B2 | TF-IDF (1–2 grams) + logistic regression | classical ML baseline |
| B3 | **Base model**: frozen `distilbert-base-uncased` [CLS] embeddings + logistic regression (no fine-tuning) | "compare with the base model" |
| B4 | **Plain prompt**: Qwen2.5-0.5B-Instruct and 1.5B-Instruct zero-shot with class definitions (lab B2 style), plus a 1-shot-per-class variant | "compare with a plain prompt" |
| FT | **Fine-tuned DistilBERT** | the deliverable |

### 6.5 Training [R]
`distilbert-base-uncased`, `max_length=64`, lr 5e-5, batch 16, 4 epochs, weight decay 0.01, warm-up 10 %, select the epoch by val macro-F1. Three seeds (42, 43, 44); report mean ± sd. Free Colab T4 or local CPU [A: 750 short texts × 4 epochs takes a few minutes on CPU]. Push the final model to a free HF Hub model repo (`<user>/tradelens-intent-distilbert`), so the Space downloads it.

### 6.6 Metrics [R]
Accuracy, macro-F1, per-class precision/recall/F1, confusion matrix on (a) synthetic test and (b) hard set. **`out_of_scope` recall** is the safety metric (a missed forecast request gets an LLM answer). Report CPU latency per query. Calibration: if max softmax < 0.5, treat as `backtest_methodology` (RAG only), which is the safe default.

---

## 7. Gradio app [R]

Tabs:
1. **Ask TradeLens**: question box → intent (with confidence), answer with citations, sources table with scores, results card (if any), "mode" badge (LLM / extractive / refused).
2. **Patterns & regimes**: dropdowns (asset, pattern, split) → metrics table vs baselines, cost sensitivity, equity curve, regime PCA scatter, per-regime table. All precomputed; no live computation needed.
3. **About & limits**: data licence credit (Binance Vision, CC BY-NC-SA 4.0), source licences, "not investment advice", known failure modes, link to repo and report.

Examples panel with ~8 clickable questions including one unanswerable and one forecast request, so the professor sees refusals immediately.

---

## 8. Free deployment (verified 23 Nov 2026)

### 8.1 What changed [V]
From the official HF docs (spaces-overview, spaces-gpus, spaces-zerogpu):
- CPU Basic: "2 vCPU | 16 GB | … | 50 GB | Free!", disk not persistent, sleeps after 48 h idle and wakes on visit.
- But: "Static Spaces are free for everyone. Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts". PRO is $9/month → **not allowed** (€0 rule).
- "Free personal accounts: accounts in good standing (verified email, account older than 30 days) can host up to 2 ZeroGPU Spaces for free."
- ZeroGPU: "exclusively compatible with the Gradio SDK"; Gradio 4+; PyTorch 2.8.0+; Python 3.10.13 or 3.12.12; default GPU duration 60 s per `@spaces.GPU` call; `torch.compile` not supported.
- Daily GPU quota per visitor tier: unauthenticated 2 min, free account 5 min, PRO 40 min. Resets 24 h after first use.
- Forum reports (not official, not staff-confirmed): Spaces created before mid-2026 on CPU Basic still run; some users hit unexplained "CPU-basic quota" errors on restart.

### 8.2 Atul has no HF account: what that means (checked 23 Nov 2026)

- **A new account cannot host the demo before the deadline.** The ZeroGPU rule is "verified email, account older than 30 days" [V, official docs]. An account created on 23 Nov becomes eligible around 23 Dec, after 15 Dec. Community posts (Jul–Sep 2026, no staff reply) say brand-new accounts see Gradio marked "Paid", cannot pick CPU Basic, and in some cases get a cpu-basic quota of 0 [community, unverified]. Static Spaces reportedly stay free [community].
- **No education route found.** The only official education material is the 2022 "Hugging Face for Education" blog (free *classroom organisations* for instructors) and an education toolkit repo archived on 17 Sep 2026. Nothing official says an edu email or a classroom gives PRO, free Space compute, or skips the 30-day rule [V: nothing found]. A third-party perks site (June 2026) mentions free classroom org workspaces only.
- **A free organisation does not help.** Docs: "Subscribe to a Team or Enterprise plan to enable ZeroGPU Spaces for all organization members" [V]. A free org cannot host a ZeroGPU Space, and Gradio on CPU Basic needs a paid plan to create.
- **Still create the account today**, so it ages, can own the classifier model repo and datasets (free), and can be added as a collaborator.

### 8.3 Plan A: ZeroGPU Gradio Space owned by a teammate's older account [R]
- Owner: any teammate (Marius, Ylias, Fabrice) whose HF account is **older than 30 days with a verified email** and who has fewer than 2 ZeroGPU Spaces. **[Q] Ask the team today.**
- Atul's workflow: the teammate creates the Space (SDK Gradio, hardware ZeroGPU, public) once, then gives Atul push access via a **fine-grained write token limited to that one Space** [A: HF fine-grained tokens can be scoped to specific repos; confirm in Settings → Access Tokens]. Atul stores it as a GitHub Actions secret and deploys with a workflow that pushes `app/` to the Space on every merge to `main`. Atul never needs the teammate's password.
- Credit both in the README: "Space hosted on <teammate>'s account; code by the TradeLens team."
- Structure:
  ```python
  import spaces, torch
  from transformers import AutoTokenizer, AutoModelForCausalLM
  tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
  llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.bfloat16)
  llm.to("cuda")                      # at module level, as ZeroGPU docs require

  @spaces.GPU(duration=30)
  def generate(prompt_text): ...      # only the LLM call is inside

  # MiniLM, FAISS and DistilBERT stay on CPU, outside @spaces.GPU
  ```
- [A] CPU code (FAISS, sentence-transformers, DistilBERT on CPU) runs normally outside GPU functions. The docs don't say so explicitly and the CPU/RAM size of ZeroGPU Spaces is **not documented [Q]**. **Verify with a hello-world Space first** before building anything else on top.
- RAM estimate [A]: Qwen 1.5B bf16 ≈ 3.1 GB, DistilBERT ≈ 0.27 GB, MiniLM ≈ 0.09 GB, FAISS + tables < 0.1 GB, Python/Gradio ≈ 0.5 GB → ~4 GB.
- Cold start [A]: model downloads of ~3.5 GB, 1–3 minutes after the Space wakes. Mitigation: open the Space shortly before submission and before Session 6.
- Professor's quota: "ZeroGPU Spaces are available to use for free to all users" [V]; 2 GPU-minutes/day anonymous. At ~3–6 s GPU per answer [A], roughly 20–40 answers. Extractive fallback covers the rest.

### 8.4 Fallbacks, in order
| # | Fallback | When | Downside |
|---|---|---|---|
| F1 | Ask the professor whether the course has (or can create) a Team/Enterprise org, or how other groups host, since the brief assumes free CPU Spaces still work | No teammate account qualifies | Depends on him; ask early (by 25 Nov). |
| F2 | Teammate's **existing** Gradio Space created before the change, updated with our code, Qwen2.5-0.5B on CPU like the lab | Teammate account qualifies for nothing new but already owns a Space | [A] Updating is not creating, but unverified; some users report quota errors on restart. 0.5B on 2 vCPU ≈ 10–30 s per answer [A]. |
| F3 | Same ZeroGPU Space, but LLM off by default: classifier + retrieval + extractive cited answers + results tab | GPU quota or queue problems | Weaker answers; generation is still evaluated offline in Colab and reported. |
| F4 | Non-HF host, **only with the professor's written OK** (the brief says "a small Gradio app hosted on a Hugging Face Space") | All HF routes fail | See 8.5. |

### 8.5 Non-HF hosting options (secondary sources, dated) [A]
From a vendor comparison verified 26–28 Sep 2026 (snapdeploy.dev) and KDnuggets (20 Apr 2026); provider pages not checked:

| Host | Free without card? | Limits | Fits our app? |
|---|---|---|---|
| Streamlit Community Cloud | Yes | ~0.7–2.7 GB RAM, sleeps after 12 h idle | Classifier + MiniLM + FAISS + extractive answers fit; Qwen generation probably does not. Needs a Streamlit rewrite of the UI (not Gradio). |
| Render | Yes | 512 MB, sleeps after 15 min | Too small. |
| PythonAnywhere | Yes | ~512 MB, 100 CPU-s/day | Too small. |
| Railway | Trial credit, then $1/month credit | 0.5 GB | Too small. |
| Koyeb, Fly.io, Cloud Run | Card or billing required | | Not allowed (€0, no card). |
| Gradio `share=True` from Colab | Yes | Link lives only while the notebook runs (about 72 h max [A]) | Only for a live session, not for unattended grading. |

None of these gives the ~4 GB needed for the full app on a free, card-free tier. HF via a teammate remains the only clean option.

Do **not** use: HF PRO, paid Inference Endpoints, Inference Providers beyond free credits (credits run out and may need a card [A]), Render/Railway/Fly paid tiers.

### 8.6 Other free services used [A]
- GitHub public repo: free.
- Google Colab free tier: T4 GPU when available; enough for classifier training and offline LLM evaluation.
- HF Hub model repo for the classifier: free to host public models.
