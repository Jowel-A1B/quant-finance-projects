# Project 2: Algorithmic Trading Strategy & Backtesting

4 ta strategy backtest kore, 8 ta stock-e tulona kore, ar walk-forward optimisation diye overfitting check kore.

## Strategies (`strategies.py`)
- SMA crossover (trend following)
- Time-series momentum
- Mean reversion (z-score, entry/exit band)
- Donchian channel breakout (Turtle-style)
- Optional volatility targeting overlay

## Backtester (`backtest.py`)
- No look-ahead: signal at close t -> position t+1
- Transaction cost (bps per unit turnover)
- Metrics: CAGR, Vol, Sharpe, MaxDD, Calmar, Turnover
- Trade stats: number of trades, win %, average / best / worst trade

## Run
    pip install -r requirements.txt
    python run.py
    python run.py --focus MSFT --cost-bps 10
    python run.py --source yfinance --tickers AAPL MSFT --start 2018-01-01

## Output (`outputs/`)
- `sharpe_matrix.csv` + `sharpe_heatmap.png` : strategy x stock
- `<ticker>_performance.csv`, `<ticker>_equity.png` : detail + drawdown
- `<ticker>_walk_forward.png` : rolling train(500d)/test(125d) SMA re-optimisation vs buy & hold

## Shikhar bishoy
Backtest-e jei parameter best, ta out-of-sample-e pray kharap hoy. Walk-forward eta-i dekhay.

Educational purpose only; financial advice noy.
