[TL-RESULTS-P1-VAL] (TradeLens results, val 2024)
Split: val (in-sample: parameters were selected on this split)
Period: 2024-01-01 to 2024-12-31
Costs: 12 bps per side
Baseline: buy-and-hold and random timing (same trades and exposure)
Hours: 8784

BTCUSDT
Params (selected on val): n_fast=24,n_slow=96
Cumulative return: 108.6 %
Sharpe: 2.16
Max drawdown: 22.8 %
Trades: 50
Exposure: 55.3 %
Buy-and-hold: cumulative return 121.0 %, Sharpe 1.77
Random timing Sharpe percentile: 94.90
Event study (24 h): mean gross forward log return 0.6 % (n = 49)
Cost sensitivity (selected params): 0 bps: Sharpe 2.49, cumulative return 135.2 %; 5 bps: Sharpe 2.35, cumulative return 123.8 %; 10 bps: Sharpe 2.22, cumulative return 112.8 %; 12 bps: Sharpe 2.16, cumulative return 108.6 %; 20 bps: Sharpe 1.95, cumulative return 92.5 %

ETHUSDT
Params (selected on val): n_fast=24,n_slow=168
Cumulative return: 70.9 %
Sharpe: 1.44
Max drawdown: 25.9 %
Trades: 38
Exposure: 53.9 %
Buy-and-hold: cumulative return 46.1 %, Sharpe 0.91
Random timing Sharpe percentile: 90.20
Event study (24 h): mean gross forward log return 0.3 % (n = 37)
Cost sensitivity (selected params): 0 bps: Sharpe 1.65, cumulative return 87.3 %; 5 bps: Sharpe 1.56, cumulative return 80.3 %; 10 bps: Sharpe 1.47, cumulative return 73.6 %; 12 bps: Sharpe 1.44, cumulative return 70.9 %; 20 bps: Sharpe 1.30, cumulative return 60.8 %

Full parameter grid (12 bps per side):
BTCUSDT n_fast=12,n_slow=48: cumulative return 48.2 %, Sharpe 1.26, max drawdown 29.0 %
BTCUSDT n_fast=24,n_slow=96: cumulative return 108.6 %, Sharpe 2.16, max drawdown 22.8 %
BTCUSDT n_fast=24,n_slow=168: cumulative return 79.2 %, Sharpe 1.73, max drawdown 15.6 %
BTCUSDT n_fast=48,n_slow=336: cumulative return 52.5 %, Sharpe 1.29, max drawdown 31.3 %
ETHUSDT n_fast=12,n_slow=48: cumulative return 31.6 %, Sharpe 0.85, max drawdown 38.1 %
ETHUSDT n_fast=24,n_slow=96: cumulative return 62.9 %, Sharpe 1.35, max drawdown 23.3 %
ETHUSDT n_fast=24,n_slow=168: cumulative return 70.9 %, Sharpe 1.44, max drawdown 25.9 %
ETHUSDT n_fast=48,n_slow=336: cumulative return 21.8 %, Sharpe 0.67, max drawdown 39.1 %

Descriptive results for this period after costs; past behaviour does not indicate future results.
