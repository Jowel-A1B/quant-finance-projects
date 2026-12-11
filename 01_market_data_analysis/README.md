# Project 1: Stock Market Data Analysis & Visualization

8 ta stock-er OHLCV data analyse kore 7 ta professional chart ar summary statistics banay.

## Ki ki ache
- Summary stats: total/annualised return, volatility, Sharpe, skew, kurtosis, max drawdown, best/worst day
- Charts (`outputs/`): rebased price performance, candlestick + volume + SMA, correlation heatmap, rolling volatility, return distribution vs normal, monthly returns heatmap, risk-return scatter
- Auto "key insights": best/worst performer, most volatile, highest/lowest correlated pair

## Run
    pip install -r requirements.txt
    python analysis.py                                   # synthetic data (offline)
    python analysis.py --focus MSFT                      # kon stock-er candlestick/distribution chai
    pip install yfinance
    python analysis.py --source yfinance --tickers AAPL MSFT NVDA --start 2020-01-01

## Files
- `analysis.py`   : main script
- `data_utils.py` : synthetic data generator + Yahoo Finance loader

Educational purpose only; financial advice noy.
