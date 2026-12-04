# 02 · Data and source register

Status tags: [V] verified 23 Nov 2026 · [A] assumed · [R] recommendation · [Q] open question.

---

## Part A · Market data: Binance Public Data (Binance Vision)

### A1. Source and access [V]

- Site: https://data.binance.vision/ (HTTP 200, checked 23 Nov 2026). The directory listing is rendered by JavaScript, so scripts must build URLs directly rather than scrape the listing.
- Helper repo: https://github.com/binance/binance-public-data (README read in full).
- URL pattern for monthly spot klines (from the README example, confirmed for our symbols):

```
https://data.binance.vision/data/spot/monthly/klines/{SYMBOL}/1h/{SYMBOL}-1h-{YYYY}-{MM}.zip
https://data.binance.vision/data/spot/monthly/klines/{SYMBOL}/1h/{SYMBOL}-1h-{YYYY}-{MM}.zip.CHECKSUM
```

Checked URLs (all HTTP 200, `application/zip`):
- `.../BTCUSDT/1h/BTCUSDT-1h-2017-08.zip` (earliest; `2017-07` returned a 4xx, so BTCUSDT 1h starts Aug 2017 [V, inferred from one request])
- `.../BTCUSDT/1h/BTCUSDT-1h-2024-01.zip` and its `.CHECKSUM`
- `.../BTCUSDT/1h/BTCUSDT-1h-2025-10.zip`
- `.../ETHUSDT/1h/ETHUSDT-1h-2025-01.zip`

Daily files exist under `/data/spot/daily/klines/...` with the same naming plus `-YYYY-MM-DD` [V from README]. Use monthly files only.

The research container could not reach data.binance.vision directly; the URLs were verified through a web fetcher. File sizes and row counts were **not** measured today. The first coding task (doc 04 §7) downloads them and produces the data-quality report.

### A2. Schema [V from README]

Spot klines CSV, **no header row**, 12 columns:

| # | Column | Type | Use in TradeLens |
|---|---|---|---|
| 0 | open_time | int | Bar start. **Milliseconds before 2025-01-01, microseconds from 2025-01-01 on** ("The timestamp for SPOT Data from January 1st 2025 onwards will be in microseconds"). Normalise: if value > 1e14, divide by 1000. |
| 1 | open | float | |
| 2 | high | float | Donchian, ATR |
| 3 | low | float | Donchian, ATR |
| 4 | close | float | Returns, signals |
| 5 | volume | float | Base-asset volume (BTC or ETH) |
| 6 | close_time | int | Bar end (= open_time + 1h − 1 unit). Same unit change. |
| 7 | quote_asset_volume | float | USDT volume, comparable across assets |
| 8 | number_of_trades | int | Activity feature (optional) |
| 9 | taker_buy_base_asset_volume | float | Taker-buy share = col9 / col5 (optional order-flow extension) |
| 10 | taker_buy_quote_asset_volume | float | |
| 11 | ignore | | Drop |

Times are UTC [A, standard for Binance; confirm from first file: the first open_time of `BTCUSDT-1h-2024-01` should equal 2024-01-01 00:00:00 UTC].

Other datasets (not needed for the MVP): `aggTrades` (aggregate trades with buyer-maker flag) and `trades`. These would allow true signed order flow, but they are large. **[R] Do not use them.**

### A3. Study period and splits [R]

| Split | Period (UTC) | Hours per asset (approx.) | Used for |
|---|---|---|---|
| Warm-up | 2020-12-01 → 2020-12-31 | ~744 | Only to fill rolling windows (up to 720 h). Never scored. |
| Train | 2021-01-01 → 2023-12-31 | ~26,280 | Fit scaler, choose K, fit K-Means, choose pattern parameters. |
| Validation | 2024-01-01 → 2024-12-31 | ~8,784 | Check parameter choice, threshold choices, regime stability. |
| Test | 2025-01-01 → 2025-12-31 | ~8,760 | Touched **once** at the end. All headline numbers come from here. |
| Optional fresh check | 2026-01-01 → 2026-10-31 | ~7,300 | Only if time allows, reported separately as "post-design data". |

Why this split: each split contains different market conditions (2021 bull and crash, 2022 bear, 2023 recovery in train; 2024 ETF rally in validation; 2025 in test). The 2025 file format change (microseconds) sits exactly at the test boundary, so the loader must handle it.

### A4. Data quality checks the pipeline must run [R]

All checks write to `reports/data_quality.md` and fail loudly. Expected results are not known yet.

1. **CHECKSUM**: verify every zip's SHA-256 against its `.CHECKSUM` file.
2. **Timestamp unit**: detect ms vs µs per file; after normalisation every open_time is a multiple of 3,600,000 ms.
3. **Duplicates**: count duplicate open_time per symbol; keep the first, log the count.
4. **Gaps**: reindex to a complete hourly UTC grid; count missing hours and list contiguous gaps > 1 h. [A] Binance has had occasional maintenance outages, so expect a few gaps. Policy: do **not** forward-fill prices into trading signals; mark the bar `missing=True`, set its return to NaN, and set positions to flat while any input window contains a missing bar.
5. **OHLC sanity**: low ≤ min(open, close) ≤ max(open, close) ≤ high; volume ≥ 0; taker_buy_base ≤ volume.
6. **Outliers**: flag |hourly log-return| > 15 % for manual review; keep them (they are real crypto moves) unless they fail check 5.
7. **Cross-asset alignment**: BTC and ETH share the same hourly index after reindexing.

### A5. Licence and redistribution [V]

- Data terms: "BINANCE VISION DATASET TERMS", Version 1.0, last updated 26 Aug 2026, at https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf (also `TERMS_AND_CONDITIONS.md` in the GitHub repo).
  - §3.1: datasets are provided under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International**.
  - §4.1 permitted uses include "academic research, non-monetized open educational projects, algorithmic historical backtesting for purely personal non-production research".
  - §4.5 (paraphrased): redistributed derivative work must credit Binance Vision and stay under CC BY-NC-SA 4.0.
  - §4.2–4.4 (paraphrased): no live trading, no selling signals, no commercial products.
- Repo code licence: MIT (README "Licence" section). The MIT licence covers the scripts, not the data.

**What this means for TradeLens [R]:** publishing a processed sample (e.g. the hourly parquet for 2 symbols, a few MB) in the GitHub repo and the HF Space is allowed for an academic, non-commercial project, provided that:
- the data folder has a `DATA_LICENSE.md` stating "Source: Binance Vision (data.binance.vision). Licensed CC BY-NC-SA 4.0. Modified: resampled/cleaned by TradeLens." and
- the README and app footer carry the same credit and say "not for commercial use".
The repo also keeps the download script so anyone can rebuild from source.

### A6. Fees for cost modelling [A]

Binance spot standard (VIP 0) fee is commonly cited as 0.10 % per side, lower with BNB discount. **Not verified today.** Use 10 bps per side as the base case and report sensitivity at 0, 5, 10 and 20 bps per side plus 1–2 bps slippage. Cite QC15/QC16 for why costs and slippage matter.

---

## Part B · RAG source register

### B1. Selection rules [R]

- Only documents whose licence allows us to index the text and show excerpts in a public demo go into the **core corpus** (counts toward the 30).
- Documents with the default arXiv licence ("arXiv.org perpetual, non-exclusive license") or an undetermined licence are **not** redistributed. They appear in the "link-only" list (B4); optionally only their abstract is indexed [A: arXiv states abstracts/metadata are CC0; verify on arxiv.org/help/license before using].
- No document is added only to reach the count. Every core document maps to at least one RAG test question or one classifier class.
- Pin versions: GitHub sources by commit hash, Wikipedia by revision id (`oldid`) captured at download time, arXiv by version (`v1`, `v2`).

### B2. Core corpus: 40 documents

Columns: ID · exact title · author/institution · URL · date or version · format · subject coverage · approx. words (prose only) · licence · accessed? · index and share?

**QuantConnect (20), Apache-2.0.** Licence files read directly in both repos. Word counts measured on the cloned text with code blocks removed.

| ID | Title | Author | URL | Date / version | Format | Coverage | Words | Licence | Accessed | Index & share |
|---|---|---|---|---|---|---|---|---|---|---|
| QC01 | Research Guide: Look-ahead Bias | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/10%20Research%20Guide/07%20Look-ahead%20Bias.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | look-ahead bias, point-in-time data | ~297 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC02 | Research Guide: Survivorship Bias | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/10%20Research%20Guide/08%20Survivorship%20Bias.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | survivorship bias | ~234 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC03 | Research Guide: Overfitting | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/10%20Research%20Guide/06%20Overfitting.php | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | overfitting, out-of-sample testing | ~113 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC04 | Research Guide: Outliers | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/10%20Research%20Guide/09%20Outliers.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | outliers, data cleaning | ~285 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC05 | Research Guide: Introduction + Data Mining Driven Research (2 short pages, merged) | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/10%20Research%20Guide/03%20Data%20Mining%20Driven%20Research.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | hypothesis-driven vs data-mining research | ~90 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC06 | Behavioral Finance: Introduction | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/11%20Behavioral%20Finance/01%20Introduction.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | behavioral finance | ~275 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC07 | Behavioral Finance: Momentum | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/11%20Behavioral%20Finance/02%20Momentum.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | momentum horizons, short-term reversal | ~306 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC08 | Behavioral Finance: Mean Reversion | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/11%20Behavioral%20Finance/03%20Mean%20Reversion.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | mean reversion, z-score, Bollinger, RSI, stop-loss | ~318 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC09 | Behavioral Finance: Dangerous Investment Biases | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/01%20Key%20Concepts/11%20Behavioral%20Finance/06%20Dangerous%20Investment%20Biases.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | 12 cognitive biases | ~1187 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC10 | Optimization > Parameters: Overfitting | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/30%20Optimization/01%20Parameters/04%20Overfitting.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | parameter overfitting | ~116 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC11 | Optimization > Parameters: Look-Ahead Bias | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/30%20Optimization/01%20Parameters/05%20Look-Ahead%20Bias.html | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | look-ahead bias in parameter choice | ~128 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC12 | Walk Forward Optimization (5 pages merged: intro, benefits, frequency, EMA crossover example, ideas) | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/30%20Optimization/02%20Walk%20Forward%20Optimization | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | walk-forward optimisation, EMA crossover | ~440 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC13 | Reality Modeling: Key Concepts | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/24%20Reality%20Modeling/01%20Key%20Concepts | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | why backtests need reality models | ~240 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC14 | Reality Modeling: Trade Fills | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/24%20Reality%20Modeling/02%20Trade%20Fills | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | fills, partial fills | ~523 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC15 | Reality Modeling: Slippage, Key Concepts | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/24%20Reality%20Modeling/03%20Slippage/01%20Key%20Concepts | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | slippage definition and drivers | ~480 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC16 | Reality Modeling: Transaction Fees, Key Concepts | QuantConnect | https://github.com/QuantConnect/Documentation/tree/ea9b5a5/03%20Writing%20Algorithms/24%20Reality%20Modeling/04%20Transaction%20Fees/01%20Key%20Concepts | repo commit ea9b5a5 (19 Nov 2026) | HTML fragment | transaction fees | ~430 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC17 | Research2Production: Stationary Processes and Z-Scores | QuantConnect | https://github.com/QuantConnect/Research/blob/d89cf67/Research2Production/Python/05%20Stationary%20Processes%20and%20Z-Scores.ipynb | repo commit d89cf67 (17 May 2024) | Jupyter, markdown cells only | stationarity, z-scores | ~310 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC18 | Research2Production: Hidden Markov Models | QuantConnect | https://github.com/QuantConnect/Research/blob/d89cf67/Research2Production/Python/07%20Hidden%20Markov%20Models.ipynb | repo commit d89cf67 (17 May 2024) | Jupyter, markdown cells only | regime detection with HMM | ~336 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC19 | Research2Production: Principal Component Analysis | QuantConnect | https://github.com/QuantConnect/Research/blob/d89cf67/Research2Production/Python/06%20Principle%20Compenent%20Analysis.ipynb | repo commit d89cf67 (17 May 2024) | Jupyter, markdown cells only | PCA, collinearity | ~303 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |
| QC20 | Analysis: EMA Cross Strategy Based on VXX | QuantConnect | https://github.com/QuantConnect/Research/blob/d89cf67/Analysis/04%20EMA%20Cross%20Strategy%20Based%20on%20VXX.ipynb | repo commit d89cf67 (17 May 2024) | Jupyter, markdown cells only | EMA crossover backtest, performance statistics | ~274 | Apache-2.0 [V] | Yes, cloned 23 Nov | Yes |

**Wikipedia (14), CC BY-SA 4.0.** All 15 candidate pages returned HTTP 200 on 23 Nov 2026 [V]. The fetched copy did not include the page footer, so the licence line is [A]: Wikipedia's standard text licence is CC BY-SA 4.0. The download script must record the footer licence and the revision id. *Algorithmic trading* was dropped (too broad, mostly HFT history).

| ID | Title | Author | URL | Date / version | Format | Coverage | Words | Licence | Accessed | Index & share |
|---|---|---|---|---|---|---|---|---|---|---|
| WP01 | Momentum investing | Wikipedia contributors | https://en.wikipedia.org/wiki/Momentum_investing | revision id at download | HTML → text | momentum definition, 3–12 month horizon | ~900 | CC BY-SA 4.0 [A] | Yes | Yes, with attribution + SA |
| WP02 | Trend following trading | Wikipedia contributors | https://en.wikipedia.org/wiki/Trend_following_trading | " | " | trend following, SMA crossover rules | ~1,700 | " | Yes | Yes |
| WP03 | Moving average crossover | Wikipedia contributors | https://en.wikipedia.org/wiki/Moving_average_crossover | " | " | fast/slow MA cross, golden/death cross | ~550 | " | Yes | Yes |
| WP04 | Bollinger Bands | Wikipedia contributors | https://en.wikipedia.org/wiki/Bollinger_Bands | " | " | MA ± K·σ, %b, bandwidth | ~1,300 | " | Yes | Yes |
| WP05 | Donchian channel | Wikipedia contributors | https://en.wikipedia.org/wiki/Donchian_channel | " | " | highest high / lowest low over n periods | ~300 | " | Yes | Yes |
| WP06 | Average true range | Wikipedia contributors | https://en.wikipedia.org/wiki/Average_true_range | " | " | true range, Wilder ATR(14) | ~550 | " | Yes | Yes |
| WP07 | Volatility (finance) | Wikipedia contributors | https://en.wikipedia.org/wiki/Volatility_(finance) | " | " | σ of log returns, √time annualisation | ~3,500 | " | Yes | Yes |
| WP08 | Volatility clustering | Wikipedia contributors | https://en.wikipedia.org/wiki/Volatility_clustering | " | " | autocorrelation of absolute returns | ~400 | " | Yes | Yes |
| WP09 | Realized variance | Wikipedia contributors | https://en.wikipedia.org/wiki/Realized_variance | " | " | RV = Σ squared intraday returns | ~1,300 | " | Yes | Yes |
| WP10 | Sharpe ratio | Wikipedia contributors | https://en.wikipedia.org/wiki/Sharpe_ratio | " | " | definition, t-stat = SR·√T, limits | ~2,000 | " | Yes | Yes |
| WP11 | Drawdown (economics) | Wikipedia contributors | https://en.wikipedia.org/wiki/Drawdown_(economics) | " | " | drawdown, max drawdown | ~900 | " | Yes | Yes |
| WP12 | Slippage (finance) | Wikipedia contributors | https://en.wikipedia.org/wiki/Slippage_(finance) | " | " | slippage definition | ~350 | " | Yes | Yes |
| WP13 | Efficient-market hypothesis | Wikipedia contributors | https://en.wikipedia.org/wiki/Efficient-market_hypothesis | " | " | weak/semi-strong/strong form, random walk; grounds refusals of price forecasts | ~5,000 | " | Yes (partial read) | Yes |
| WP14 | Technical analysis | Wikipedia contributors | https://en.wikipedia.org/wiki/Technical_analysis | " | " | chart-pattern trading and its empirical criticism | ~8,000 | " | Yes (partial read) | Yes |

**arXiv with a reuse-friendly licence (4).** Licences read from the arXiv abstract or HTML page [V].

| ID | Title | Authors | URL | Date / version | Format | Coverage | Licence | Accessed | Index & share |
|---|---|---|---|---|---|---|---|---|---|
| AX01 | Stylized Facts of High-Frequency Bitcoin Time Series | Y. Tang, K. Arias-Calluari, M. N. Najafi, M. S. Harré, F. Alonso-Marroquin | https://arxiv.org/abs/2402.11930 | v1 19 Feb 2024; v2 22 Jun 2025 | HTML / PDF | intraday BTC returns: heavy tails, Hurst ≈ 0.42→0.49, multifractality | CC BY 4.0 [V] | Yes (abstract + summary) | Yes, with attribution |
| AX02 | Is Trend Still Your Friend? A Microstructural Account of the Demise of Short-Term Trend-Following | J. G. Kurth, Z. Eisler, A. Rej, J.-P. Bouchaud | https://arxiv.org/abs/2607.01550 | v1, 2 Jul 2026 | HTML | short-term trend PnL decline since ~2008; why short horizons are hard | CC BY 4.0 [V] | Yes | Yes |
| AX03 | Systematic Trend-Following with Adaptive Portfolio Construction: Enhancing Risk-Adjusted Alpha in Cryptocurrency Markets | D. Bui, T. Nguyen | https://arxiv.org/abs/2602.11708 | v1, 12 Feb 2026 | HTML | 6-hour crypto momentum with ATR stops; author-reported OOS Sharpe 2.41 (2022–2024). Useful as a *claim to treat sceptically*. | CC BY 4.0 [V] | Yes | Yes |
| AX04 | Machine Learning-Based Bitcoin Trading Under Transaction Costs: Evidence From Walk-Forward Forecasting | A. Bysik, R. Ślepaczuk | https://arxiv.org/abs/2606.00060 | v1, May 2026 | HTML | hourly BTC/USDT, 27-fold walk-forward, cost-aware filter at 10 bp | CC BY-NC-ND 4.0 [V, from HTML page] | Yes | Yes, verbatim excerpts only, non-commercial, no modification of the text |

**Binance data documentation (2).**

| ID | Title | Author | URL | Date / version | Format | Coverage | Licence | Accessed | Index & share |
|---|---|---|---|---|---|---|---|---|---|
| BN01 | binance-public-data README | Binance | https://github.com/binance/binance-public-data | master, read 23 Nov 2026 | Markdown | kline schema, µs timestamps from 2025, URL patterns, CHECKSUM | MIT (README) [V] | Yes | Yes |
| BN02 | Binance Vision Dataset Terms v1.0 | Binance | https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf | v1.0, 26 Aug 2026 | PDF / Markdown | data licence, permitted uses | [Q] The terms text itself sits in the MIT-licensed repo as TERMS_AND_CONDITIONS.md [V]; treat as quotable | Yes | Yes (quote, do not modify) |

**Total core corpus: 40 documents** (20 QuantConnect + 14 Wikipedia + 4 arXiv + 2 Binance). If one is dropped for quality, there are still 39 ≥ 30.

Coverage check against the brief's topics [R]:

| Topic | Documents |
|---|---|
| Momentum / trend | QC07, QC12, QC20, WP01, WP02, WP03, AX02, AX03 |
| Mean reversion | QC08, QC17, WP04 |
| Volatility / breakouts / regimes | QC18, QC19, WP05, WP06, WP07, WP08, WP09, AX01 |
| Order flow / volume | BN01 (taker-buy fields), WP14 (volume in TA); weak, see note |
| Backtesting, costs, bias | QC01–QC05, QC10, QC11, QC13–QC16, WP10, WP11, WP12, AX04 |
| Market efficiency / limits (for refusals) | WP13, WP14, QC06, QC09 |
| Data provenance | BN01, BN02 |

Note [Q]: order flow coverage is thin among shareable sources. The best order-flow paper found (Cont, Kukanov, Stoikov, 1011.6402) has the default arXiv licence, so it is link-only. This matches the decision to keep order flow optional.

### B3. Project-authored documents (indexed, not counted toward the 30) [R]

Written by the team, versioned in the repo, cited as `[TL-…]`:
- `TL-METHOD`: definitions of the three patterns, regimes, metrics and splits (from doc 03, shortened).
- `TL-DATA`: data card (source, period, quality report results, licence).
- `TL-RESULTS-*`: one auto-generated results card per pattern × split and per regime table, written by the pipeline from computed numbers. This is how the RAG can answer "how did momentum do in 2025?" with real numbers without the LLM computing anything.

### B4. Link-only / abstract-only list (not counted)

Licence is the default arXiv licence or not determined. Cite with a link; do not ship full text.

| ID | Title | Authors | URL | Licence | Why useful |
|---|---|---|---|---|---|
| LX01 | The price impact of order book events | R. Cont, A. Kukanov, S. Stoikov | https://arxiv.org/abs/1011.6402 (v3) | arXiv non-exclusive [V] | Order flow imbalance definition |
| LX02 | Short-horizon mean reversion in cryptocurrency markets: a matched cross-market measurement | N. A. Kitron, J. M. Wengrowicz | https://arxiv.org/abs/2608.21888 (v1, 22 Aug 2026) | arXiv non-exclusive [V] | 15-min reversal on 183 Binance pairs; gross edge ~1.3 bp vs 5 bp round trip, i.e. costs kill it |
| LX03 | Automated regime classification in multidimensional time series data using sliced Wasserstein k-means clustering | Q. Luan, J. Hamp | https://arxiv.org/abs/2310.01285 (v2) | arXiv non-exclusive [V] | k-means regime classification |
| LX04 | Clustering Market Regimes using the Wasserstein Distance | B. Horvath, Z. Issa, A. Muguruza | https://arxiv.org/abs/2110.11848 | not determined | regime clustering vs HMM |
| LX05 | Dynamic Investment Strategies Through Market Classification and Volatility: A Machine Learning Approach | J. Li, W. Xie, L. Seco | https://arxiv.org/abs/2504.02841 | not determined | K-means volatility states |
| LX06 | Two centuries of trend following | Y. Lempérière, C. Deremble, P. Seager, M. Potters, J.-P. Bouchaud | https://arxiv.org/abs/1404.3274 | not determined | long-run trend evidence |
| LX07 | A Horserace of Volatility Models for Cryptocurrency: Evidence from Bitcoin Spot and Option Markets | Y. Chi, W. Hao | https://arxiv.org/abs/2010.07402 | not determined | volatility models on Binance BTC |
| LX08 | Why have asset price properties changed so little in 200 years | J.-P. Bouchaud, D. Challet | https://arxiv.org/abs/1605.00634 | not determined | persistence of trends |
| LX09 | Breaking the Trend: How to Avoid Cherry-Picked Signals | S. Valeyre | https://arxiv.org/abs/2504.10914 | not determined | avoiding cherry-picked trend signals |

Not read (rate-limited): 1103.4934, 2108.05801, 2611.24133. Excluded.

Classic references to cite in the report only (not in the corpus, not free to redistribute): Jegadeesh & Titman (1993) momentum; Moskowitz, Ooi & Pedersen (2012) time-series momentum; Bailey, Borwein, López de Prado & Zhu (2014) probability of backtest overfitting; Bailey & López de Prado (2014) deflated Sharpe ratio; Newey & West (1987) HAC standard errors; Cont (2001) stylized facts. [A] bibliographic details from memory; check before citing.

### B5. How to build the corpus reproducibly [R]

`scripts/build_corpus.py` (to be written) does:
1. QuantConnect: `git clone --depth 1` both repos, `git checkout` the pinned commits (Documentation `ea9b5a5`, Research `d89cf67`), read the listed paths, strip `<pre>` code blocks, PHP blocks and HTML tags; for notebooks keep markdown cells only.
2. Wikipedia: call the REST/Action API (e.g. `https://en.wikipedia.org/w/api.php?action=query&prop=extracts|revisions&explaintext=1&titles=...`), store plain text plus `revid`, set a descriptive User-Agent with no personal email. [A] API reachable from Atul's machine; it was not reachable from the research container.
3. arXiv AX01–AX04: download the HTML version of the pinned version, extract text, drop references section.
4. Binance: copy README and terms from the cloned repo.
5. Write `data/corpus/{doc_id}.txt` + `data/corpus/manifest.csv` with every column of the register + `sha256` of the text.
