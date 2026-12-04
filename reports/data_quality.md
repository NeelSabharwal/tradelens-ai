# Data quality report

- Config hash `bad76086f299fb1a8f1b33a59b69fce68cb2d4c937ae2c19a890fa7d854bedb8`
- Git commit `7eac6a68622ff7cbffc1b90261caa29518f854f9`
- Source `https://data.binance.vision/data/spot/monthly/klines`
- Raw archives in `data/raw`
- Symbols BTCUSDT, ETHUSDT, interval 1h, months 2020-12 to 2025-12
- Absolute log-return threshold 0.15
- Configured seeds 42, 43, 44

All timestamps are UTC.

## BTCUSDT

| Check | Value | Status |
| --- | --- | --- |
| Rows (raw) | 44550 | Info |
| Duplicates | 0 | Info |
| Missing hours | 18 | Info |
| Gaps longer than one hour | 5 | Info |
| Absolute log-return outliers | 0 | Info |
| First timestamp | 2020-12-01 00:00 | Info |
| Last timestamp | 2025-12-31 23:00 | Info |
| Hour alignment | 0 | Passed |
| OHLC bounds | 0 | Passed |
| Nonnegative volume | 0 | Passed |
| Taker-buy base volume within total volume | 0 | Passed |

### Gaps longer than one hour

- 2020-12-21 15:00 to 2020-12-21 17:00 (3 hours)
- 2021-04-20 02:00 to 2021-04-20 03:00 (2 hours)
- 2021-04-25 05:00 to 2021-04-25 07:00 (3 hours)
- 2021-08-13 02:00 to 2021-08-13 05:00 (4 hours)
- 2021-09-29 07:00 to 2021-09-29 08:00 (2 hours)

## ETHUSDT

| Check | Value | Status |
| --- | --- | --- |
| Rows (raw) | 44550 | Info |
| Duplicates | 0 | Info |
| Missing hours | 18 | Info |
| Gaps longer than one hour | 5 | Info |
| Absolute log-return outliers | 0 | Info |
| First timestamp | 2020-12-01 00:00 | Info |
| Last timestamp | 2025-12-31 23:00 | Info |
| Hour alignment | 0 | Passed |
| OHLC bounds | 0 | Passed |
| Nonnegative volume | 0 | Passed |
| Taker-buy base volume within total volume | 0 | Passed |

### Gaps longer than one hour

- 2020-12-21 15:00 to 2020-12-21 17:00 (3 hours)
- 2021-04-20 02:00 to 2021-04-20 03:00 (2 hours)
- 2021-04-25 05:00 to 2021-04-25 07:00 (3 hours)
- 2021-08-13 02:00 to 2021-08-13 05:00 (4 hours)
- 2021-09-29 07:00 to 2021-09-29 08:00 (2 hours)

## All symbols

| Check | Value | Status |
| --- | --- | --- |
| Cross-asset alignment | Yes | Passed |
| Verified archives | 122 | Passed |
