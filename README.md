# TradeLens AI

TradeLens AI is a cited research assistant for historical BTC and ETH hourly trading patterns. Ask about trading research methods or explore prepared backtests, baselines, cost sensitivity, equity curves, and market regimes. Validation (val) figures are in-sample for parameter selection.

Historical research only. Not investment advice.

[Open the demo on Hugging Face](https://huggingface.co/spaces/NeelSabharwal/tradelens-ai)

Hosted as a ZeroGPU Space on the owner's Hugging Face PRO account (Gradio Spaces need a paid plan since mid-2026).

## Reproduce the research

From the repository root, run these commands in order.

```bash
make setup
make data
make test
make results
make regimes
make cards
make app-data
make corpus
make eval
```

After setup, `make all` runs data, results, regimes, results cards, app data, corpus and evaluation in order. Results use train and validation by default, and retrieval evaluation uses development questions. The repository includes prepared demo artifacts.

- [notebooks/train_classifier_colab.ipynb](notebooks/train_classifier_colab.ipynb) trains and evaluates the intent classifier.
- [notebooks/demo_share.ipynb](notebooks/demo_share.ipynb) stages the app and launches it with a Gradio share link.

Keep the test split and sealed evaluation inputs untouched until the owner says “freeze” in [coord/QUESTIONS.md](coord/QUESTIONS.md). After approval, set `FREEZE=1` for the one-time test evaluation and record artifact provenance. Leave it unset for routine runs and demo staging.

## Run the demo locally

- `make app` launches on localhost.
- `make app-extractive` launches with source excerpts and no LLM generation.
- `make app-share` or `python app/app.py --share` creates a public Gradio link. Activate `.venv` before using the direct Python command.
- `make space` assembles the standalone app at `build/space`.

Set `TRADELENS_LLM_BACKEND` to choose `extractive`, `cpu` (the local default, with Qwen2.5-0.5B-Instruct), `gpu` (Qwen2.5-7B-Instruct on CUDA), or `auto` (GPU when CUDA or ZeroGPU is available, CPU otherwise). ZeroGPU defaults to `auto`. `TRADELENS_ROOT` overrides the project or staged root and `TRADELENS_CONFIG` overrides the YAML settings path.

The intent classifier uses a local checkpoint if it passes provenance checks. With no local checkpoint, an optional `classifier.hub_id` enables loading a public checkpoint from the Hugging Face cache after the same checks. Keyword rules serve as a fallback.

## Data, licences, and credits

Binance Vision provides the hourly BTCUSDT and ETHUSDT market data. The cleaned data and derived tables carry the CC BY-NC-SA 4.0 licence for non-commercial use. [Market data licence](data/processed/DATA_LICENSE.md)

The corpus credits QuantConnect (20 Apache-2.0 documents), Wikipedia contributors (14 CC BY-SA 4.0), arXiv authors (3 CC BY 4.0 and 1 CC BY-NC-ND 4.0), and Binance (2 MIT as recorded in the manifest). LX papers are link-only and excluded from the distributed corpus. [Corpus manifest](data/corpus/manifest.csv) · [Source register](docs/research/02_data_and_source_register.md)

The spelling fix uses the whole-word list from the all-MiniLM-L6-v2 (BERT uncased) WordPiece vocabulary, Apache-2.0: [word list](data/spelling/english_words.txt).
