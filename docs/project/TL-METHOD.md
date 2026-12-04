# TradeLens method notes (TL-METHOD)

TradeLens studies three simple hourly trading patterns on Binance BTCUSDT and ETHUSDT spot data. It is historical research only. It does not forecast prices and does not give trading advice.

## Timing and look-ahead
A signal at hour t uses only bars that closed at or before t. The position decided at the close of hour t is held during the next hour, t+1. Acting at the close of the bar that produced the signal would be look-ahead bias, so it is not allowed. The strategy return in hour t+1 is the position times the simple price return of that hour, minus the cost per side times the change in position.

## Data splits
The data are split by calendar time. December 2020 is warm-up only. Training covers 2021 to 2023, validation covers 2024, and the test split covers 2025. Parameters are chosen on the validation split only. The test split is sealed: it is evaluated once, after the owner freezes the system, and every parameter combination's test result is published, not only the chosen one.

## Pattern P1: moving-average trend
P1 compares a fast and a slow simple moving average of hourly closes. The position is long when the fast average is above the slow average and flat otherwise. The tested window pairs, in hours, are 12/48, 24/96, 24/168 and 48/336.

## Pattern P2: z-score mean reversion
P2 measures how far the close is from its n-hour average, in units of the n-hour standard deviation (a z-score). It enters long when the z-score falls below minus k, and exits when the z-score returns to zero or above, or after 48 hours (a time stop). The tested windows are 24 and 72 hours, and k is 1.5, 2.0 or 2.5.

## Pattern P3: Donchian breakout
P3 enters long when the close rises above the highest high of the previous n hours. The current bar is excluded from the channel. It exits when the close falls below the lowest low of the previous n/2 hours. The tested values of n are 24, 72 and 168 hours.

## Missing hours
Hours missing from the exchange files are kept as empty rows. Prices are never filled forward. Any pattern whose input window contains a missing hour is flat at that hour.

## Costs and metrics
The base cost is 10 basis points of fee plus 2 basis points of slippage per side, 12 basis points in total. Results are also reported at 0, 5, 10 and 20 basis points per side. Returns are annualised with 8,760 hours per year because crypto markets trade every hour. The Sharpe ratio uses a zero risk-free rate. Other metrics are cumulative return, CAGR, maximum drawdown, turnover, exposure, number of trades, win rate and costs paid.

## Baselines
Every strategy is compared on the same split and asset with buy-and-hold, with staying flat, and with 1,000 random-timing series that have the same number of trades, the same number of hours in the market and the same final state. The share of random series with a lower Sharpe ratio is the strategy's Sharpe percentile, a check against luck.

## Event study
For each first hour in which a pattern turns on, TradeLens measures the log return over the next 1, 4 and 24 hours, using only windows inside the same split and only non-overlapping events. It reports the number of events, mean, median, share of positive outcomes, a Newey-West p-value and a block-bootstrap p-value. With fewer than 30 events it reports "too few events".

## Regimes
Market regimes are K-Means clusters of five backward-looking features, fitted on the training split only. They describe past market states; they are not predictions.

## How to read results
Results are phrased with their period, split, cost assumption and baseline, for example "in the 2024 validation period, after 12 bps per side, P1 returned A % versus buy-and-hold B %". All numbers come from tables computed by the TradeLens pipeline.
