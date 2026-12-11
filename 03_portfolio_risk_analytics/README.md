# Project 3: Portfolio Performance & Risk Analytics

Ekta weighted portfolio-r performance ar risk benchmark-er sathe measure kore.

## Metrics
- Performance: annualised return, volatility, Sharpe, Sortino, Max Drawdown, Calmar
- vs benchmark: Beta, Alpha (CAPM), Tracking Error, Information Ratio
- Risk: Historical VaR/CVaR (95%, 99%), Parametric VaR, Monte Carlo VaR/CVaR, 10-day VaR, VaR in currency
- Risk contribution per asset (weight vs actual risk share)
- Random-portfolio efficient frontier: max-Sharpe ar min-volatility portfolio (approximate)
- Dashboard (`outputs/risk_dashboard.png`): growth, drawdown, return distribution + VaR, rolling Sharpe, risk contribution, frontier

## Run
    pip install -r requirements.txt
    python portfolio.py
    python portfolio.py --weights AAPL=0.4,MSFT=0.3,JPM=0.2,XOM=0.1 --value 50000
    python portfolio.py --source yfinance --weights AAPL=0.5,MSFT=0.5 --start 2020-01-01

## Notes
- Weights constant dhora hoyeche (daily rebalanced). Weights auto-normalise hoy.
- Historical VaR past data theke; parametric/Monte Carlo normal distribution dhore (fat tail miss kore).
- Frontier random sampling-e (20,000 portfolio), exact optimiser noy.

Educational purpose only; financial advice noy.
