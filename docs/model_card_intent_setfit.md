---
license: apache-2.0
base_model: sentence-transformers/all-MiniLM-L6-v2
language: en
pipeline_tag: text-classification
library_name: setfit
tags:
- setfit
- text-classification
- intent-classification
- education
---

# TradeLens intent classifier (SetFit, MiniLM)

A small SetFit model, built on `all-MiniLM-L6-v2`, that routes questions in **TradeLens AI**, a university research and education project about historical BTC and ETH hourly trading patterns. It sorts a question into one of six intents, so the app can attach the right historical results card or refuse questions it should not answer. It replaced the earlier DistilBERT classifier (`NeelSabharwal/tradelens-intent-distilbert`), which the project still reports as a comparison.

**For research and education only. Not investment advice.** The model classifies the topic of a question; it says nothing about markets.

## Labels

| id | label | meaning |
|---|---|---|
| 0 | `momentum_trend` | questions about moving-average / trend patterns |
| 1 | `mean_reversion` | questions about z-score / mean-reversion patterns |
| 2 | `volatility_regime` | questions about volatility, breakouts and market regimes |
| 3 | `volume_orderflow` | questions about volume and taker-buy fields |
| 4 | `backtest_methodology` | questions about backtesting method (costs, look-ahead bias, splits) |
| 5 | `out_of_scope` | price forecasts, trading advice and unrelated questions |

In the app, a prediction whose top probability is below 0.5 falls back to `backtest_methodology`. An `out_of_scope` prediction with probability ≥ 0.6 triggers a fixed refusal.

## Training data

- 1,418 English questions (976 train / 221 val / 221 test), about 212–258 per class.
- They come from 90 seed questions written and reviewed by the project owner (15 per class). Each seed was expanded in two ways:
  - rule-based paraphrases;
  - with a local Qwen2.5-7B-Instruct model, up to 6 paraphrases and 2 "hard negatives". A hard negative is a question close to the seed that belongs to a neighbouring intent.
- Near-duplicates were removed, and the train/val/test split keeps every row of a seed group together.
- The questions are synthetic, with no personal data. Paraphrases of the same seed share wording, so scores on this data are optimistic compared with real user questions.

## Training

- Base model: `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0). SetFit 1.2: contrastive fine-tuning of the sentence encoder, then a logistic-regression head.
- Settings: 5 contrastive pairs per training row, 1 epoch, batch size 16, max length 64. These were chosen for CPU training time.
- Trained on the train split only. Three seeds were trained (42, 43, 44); this checkpoint is seed 42.

## Evaluation (validation split, 221 questions)

| | Macro-F1 | Out-of-scope recall |
|---|---|---|
| This checkpoint (seed 42) | 0.877 | 0.95 |
| Mean ± sd over seeds 42/43/44 | 0.881 ± 0.004 | 0.97 ± 0.01 |
| DistilBERT comparison, mean over the same seeds | 0.803 ± 0.016 | 0.70 ± 0.05 |

- The model family was chosen on this validation split, so these figures are in-sample for that choice.
- The held-out test split and an owner-written hard set are kept sealed for the project's final evaluation.
- Median CPU latency is about 6 ms per question.

## Limitations

- English only, short questions, six fixed intents.
- Trained on synthetic paraphrases, so expect lower accuracy on real phrasing. Some generated rows carry noisy labels.
- It can mislabel forecast or advice requests that are worded unusually. The app adds retrieval thresholds and answer checks on top.

## Use

```python
from setfit import SetFitModel
model = SetFitModel.from_pretrained("NeelSabharwal/tradelens-intent-setfit")
model.predict_proba(["How can I test mean reversion without look-ahead bias?"])
```

Columns follow the label ids above. `tradelens_meta.json` records the training-config hash, the dataset SHA-256, the model family and the seed, so the TradeLens app can check the checkpoint's provenance. `tradelens_calibration.json` holds a temperature and an out-of-scope threshold fitted on the validation split. They are used only in the project's evaluation, not by default in the app.

Project code: https://github.com/NeelSabharwal/tradelens-ai
