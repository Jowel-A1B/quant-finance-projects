# Project 4: Technical Indicator Analysis (RSI, MACD & Moving Average)

Indicator-gulo scratch theke (pandas diye) implement kora, signal banano, chart kora ar backtest kora.

## Indicators (`indicators.py`)
- SMA / EMA
- RSI (Wilder smoothing, 14)
- MACD (12, 26, 9) with histogram
- Bollinger Bands (20, 2) + %B

## Signals & backtest (long/flat)
- MA Cross 50/200 (golden / death cross)
- MACD line vs signal line
- RSI 30/55 (30-er niche kinbe, 55-er upore bechbe)
- Combined: uptrend AND MACD bullish AND RSI < 70

## Run
    pip install -r requirements.txt
    python analysis.py
    python analysis.py --focus MSFT
    python analysis.py --source yfinance --tickers AAPL TSLA --start 2018-01-01

## Output (`outputs/`)
- `<ticker>_indicator_dashboard.png` : price + SMA + Bollinger + cross markers, MACD panel, RSI panel
- `<ticker>_indicator_backtest.csv`, `<ticker>_indicator_equity.png` : strategy vs buy & hold
- `latest_signals.csv` : sob stock-er current RSI/MACD/trend state ar bull score (0-3)

Educational purpose only; financial advice noy.
