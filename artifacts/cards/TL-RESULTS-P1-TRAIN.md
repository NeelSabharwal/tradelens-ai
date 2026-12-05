[TL-RESULTS-P1-TRAIN] (TradeLens results, train 2021)
Split: train
Period: 2021-01-01 to 2023-12-31
Costs: 12 bps per side
Baseline: buy-and-hold and random timing (same trades and exposure)
Hours: 26280

BTCUSDT
Params (selected on val): n_fast=24,n_slow=96
Cumulative return: -12.9 %
Sharpe: 0.11
Max drawdown: 69.5 %
Trades: 185
Exposure: 49.1 %
Buy-and-hold: cumulative return 41.4 %, Sharpe 0.51
Random timing Sharpe percentile: 58.40
Event study (24 h): mean gross forward log return -0.1 % (n = 175)
Cost sensitivity (selected params): 0 bps: Sharpe 0.45, cumulative return 35.8 %; 5 bps: Sharpe 0.31, cumulative return 12.9 %; 10 bps: Sharpe 0.17, cumulative return -6.2 %; 12 bps: Sharpe 0.11, cumulative return -12.9 %; 20 bps: Sharpe -0.12, cumulative return -35.2 %

ETHUSDT
Params (selected on val): n_fast=24,n_slow=168
Cumulative return: 58.6 %
Sharpe: 0.55
Max drawdown: 55.0 %
Trades: 118
Exposure: 51.0 %
Buy-and-hold: cumulative return 196.3 %, Sharpe 0.85
Random timing Sharpe percentile: 63.50
Event study (24 h): mean gross forward log return 0.3 % (n = 116)
Cost sensitivity (selected params): 0 bps: Sharpe 0.73, cumulative return 110.5 %; 5 bps: Sharpe 0.65, cumulative return 87.1 %; 10 bps: Sharpe 0.58, cumulative return 66.2 %; 12 bps: Sharpe 0.55, cumulative return 58.6 %; 20 bps: Sharpe 0.44, cumulative return 31.2 %

Full parameter grid (12 bps per side):
BTCUSDT n_fast=12,n_slow=48: cumulative return -48.8 %, Sharpe -0.29, max drawdown 80.1 %
BTCUSDT n_fast=24,n_slow=96: cumulative return -12.9 %, Sharpe 0.11, max drawdown 69.5 %
BTCUSDT n_fast=24,n_slow=168: cumulative return -32.5 %, Sharpe -0.10, max drawdown 75.4 %
BTCUSDT n_fast=48,n_slow=336: cumulative return -23.3 %, Sharpe -0.04, max drawdown 65.4 %
ETHUSDT n_fast=12,n_slow=48: cumulative return -20.3 %, Sharpe 0.15, max drawdown 72.7 %
ETHUSDT n_fast=24,n_slow=96: cumulative return 14.8 %, Sharpe 0.36, max drawdown 71.3 %
ETHUSDT n_fast=24,n_slow=168: cumulative return 58.6 %, Sharpe 0.55, max drawdown 55.0 %
ETHUSDT n_fast=48,n_slow=336: cumulative return 115.2 %, Sharpe 0.76, max drawdown 53.2 %

Descriptive results for this period after costs; past behaviour does not indicate future results.
