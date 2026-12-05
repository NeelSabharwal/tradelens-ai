---
title: TradeLens AI
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: other
short_description: Cited research on historical BTC and ETH patterns
---

# TradeLens AI

Ask questions about historical BTC and ETH hourly trading patterns and research methods. Answers cite the research corpus and prepared results cards. The Patterns & regimes tab shows backtests, baselines, cost sensitivity, equity curves, and market regimes.

Historical research only. Not investment advice.

Validation (val) figures are in-sample for parameter selection.

## Backends

Set `TRADELENS_LLM_BACKEND` to `extractive` for source excerpts, `cpu` for Qwen2.5-0.5B-Instruct, `gpu` for Qwen2.5-1.5B-Instruct, or `auto` to select GPU when CUDA or ZeroGPU is available and CPU otherwise. ZeroGPU uses `auto` by default.

## Data and corpus credits

Market data comes from Binance Vision and is licensed under CC BY-NC-SA 4.0 for non-commercial use. TradeLens cleaned and split the hourly data and computed the derived results. [Market data licence](data/processed/DATA_LICENSE.md)

The corpus manifest credits 40 documents by licence.

| Source | Licence | Documents |
| --- | --- | ---: |
| QuantConnect | Apache-2.0 | 20 |
| Wikipedia contributors | CC BY-SA 4.0 | 14 |
| arXiv authors | CC BY 4.0 | 3 |
| arXiv authors | CC BY-NC-ND 4.0 | 1 |
| Binance | MIT (as recorded in the manifest) | 2 |

The licence texts are under `data/corpus/LICENSES/`.

The LX papers are link-only and excluded from the packaged corpus. [Corpus manifest](data/corpus/manifest.csv) · [GitHub repository](https://github.com/NeelSabharwal/tradelens-ai)
