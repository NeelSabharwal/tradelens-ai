# TradeLens data card (TL-DATA)

## Source
Hourly spot klines (candles) for BTCUSDT and ETHUSDT from Binance Public Data (data.binance.vision), monthly files from December 2020 to December 2025. Each file is checked against its published SHA-256 checksum before use. No exchange API and no API keys are used.

## Licence
Binance Vision market data is licensed CC BY-NC-SA 4.0: non-commercial use, attribution, share-alike. TradeLens modifies the data (timestamps normalised, missing hours inserted) and redistributes the processed file under the same licence, with credit to Binance.

## Fields
Each hourly row has: symbol, open time (milliseconds, UTC), open, high, low, close, volume, close time, quote asset volume, number of trades, taker buy base volume, taker buy quote volume, a missing flag and the split name. From January 2025 Binance files use microsecond timestamps; TradeLens converts them to milliseconds.

## Coverage and quality
Both symbols share one hourly index from 2020-12-01 00:00 to 2025-12-31 23:00 UTC. The quality report found 0 duplicate rows, 0 hour-alignment errors, 0 OHLC violations and 0 hours with an absolute log return above 15 %. 18 hours are missing for each symbol, the same hours for BTC and ETH, with 5 gaps longer than one hour, all in December 2020 and 2021. Missing hours stay as empty rows and are never filled.

## Splits
Warm-up: December 2020. Train: 2021-01-01 to 2023-12-31. Validation: 2024. Test: 2025 (sealed until the owner's freeze).

## Limits
Spot klines only: no order book, no individual trades, no futures or funding data. Order-flow questions can only use the taker-buy fields of the klines. Hourly bars hide moves inside the hour.
