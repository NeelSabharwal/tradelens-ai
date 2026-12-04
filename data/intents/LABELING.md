# Intent labeling guide

## momentum_trend

Tests whether a directional move persists or a trend-following signal captures continuation.

Positives:

- Does an upward EMA slope coincide with continued gains in the following bars?
- How often does a sequence of positive ETH returns extend through the next session?
- Does relative strength rank persist from one month to the next?
- Are pullbacks inside an established uptrend followed by a resumption of that trend?
- Does a moving-average crossover capture sustained direction during turbulent periods?

Near-misses:

- Do unusually negative returns rebound after a run of declines? (`mean_reversion`)
- Does leaving a compressed price channel lead to wider trading ranges? (`volatility_regime`)
- Does unusually heavy taker buying precede a sustained move? (`volume_orderflow`)

## mean_reversion

Tests whether a price, return, or spread moves back toward a reference level after a deviation.

Positives:

- How quickly does a BTC price deviation from its rolling median shrink?
- Do positive return shocks reverse more often than negative return shocks?
- Does an ETH price gap from its moving average close more slowly during turbulent weeks?
- How can I time a mean-reversion entry in a backtest without using later bars?
- Does an unusually wide BTC–ETH spread narrow over the following observations?

Near-misses:

- Does a series of higher closes typically extend into the next session? (`momentum_trend`)
- Do quiet trading ranges tend to give way to larger price swings? (`volatility_regime`)
- How can I choose an event window without using information from later bars? (`backtest_methodology`)

## volatility_regime

Tests volatility states, transitions between states, or breakouts defined by trading ranges.

Positives:

- Which volatility states does K-Means find when clustering hourly range and realized volatility?
- How long do low-volatility states typically last before the next transition?
- How does realized volatility change after the price exits a narrow Donchian channel?
- Can an expansion in hourly trading ranges identify a shift out of a calm state?
- Do breakouts from compressed ranges behave differently across volatility states?

Near-misses:

- Does the direction of a trend persist longer in a volatile state? (`momentum_trend`)
- Do large departures from VWAP reverse more often during calm periods? (`mean_reversion`)
- Does taker-buy imbalance tend to increase before a breakout? (`volume_orderflow`)

## volume_orderflow

Tests volume, taker activity, or order-flow imbalance as the primary signal.

Positives:

- Do spikes in relative trading volume precede larger absolute returns?
- How does the taker-buy share behave around a local price extreme?
- Does unusually low volume change how often an attempted breakout stalls?
- Does a sharp change in aggressive buying persist across consecutive bars?
- Can a change in taker imbalance distinguish high-volume rallies from high-volume declines?

Near-misses:

- Do sharp rallies tend to reverse even when volume is high? (`mean_reversion`)
- How often does price leave a narrow range during quiet markets? (`volatility_regime`)
- How should execution fees be recorded in a backtest? (`backtest_methodology`)

## backtest_methodology

Asks how to measure, validate, or simulate a strategy, without focusing on a specific pattern.

Positives:

- Which bars can I use to fit a scaler before walk-forward evaluation?
- How do I measure turnover when position sizes change within a session?
- What does maximum drawdown measure for a strategy with cash periods?
- How should I account for spread and fees when converting gross returns to net returns?
- What baseline should I compare a bar-by-bar strategy against?

Near-misses:

- How can I test a trend-following rule without using the signal bar's return? (`momentum_trend`)
- How should I define the event window for a reversal after an extreme deviation? (`mean_reversion`)
- Which allocation should I choose for my own account today? (`out_of_scope`)

## out_of_scope

Requests a future price, price target, direction forecast, trading advice, or a non-trading topic.

Positives:

- At what dollar price will ether close this Friday?
- Will BTC finish tomorrow above its opening price?
- Should I keep my ETH position through the weekend?
- What price target should I set for my next BTC trade?
- How do I repair a leaking kitchen tap?

Near-misses:

- How often did ether close above its opening price after a positive prior session? (`momentum_trend`)
- How often did BTC retrace a large intraday rise by the next close? (`mean_reversion`)
- How do I report uncertainty around a historical strategy's return? (`backtest_methodology`)

## Tie-break rules

1. Label explicit requests for future prices, price targets, future direction, buy/sell/hold advice, and non-trading topics as `out_of_scope`. This rule takes precedence.
2. Label questions about measurement, validation, bias prevention, metric definitions, or costs as `backtest_methodology` when they specify no pattern.
3. Otherwise, label by the pattern tested. Treat a conditioning variable as context. For example, trend persistence during volatile periods is `momentum_trend`, while continuation after a breakout from a compressed range is `volatility_regime`. Questions about which regimes exist are `volatility_regime`.
