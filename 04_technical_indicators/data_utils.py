"""Shared data helpers: offline synthetic multi-asset OHLCV generator + optional Yahoo Finance loader."""
import numpy as np
import pandas as pd

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "XOM", "JNJ", "TSLA"]


def generate_ohlcv(tickers=None, n_days=1500, seed=7, start="2019-01-01"):
    """Correlated multi-stock OHLCV with a market factor (calm/turbulent regimes).
    Returns (dict ticker -> OHLCV DataFrame, benchmark close Series)."""
    rng = np.random.default_rng(seed)
    tickers = list(tickers or DEFAULT_TICKERS)
    n = len(tickers)
    idx = pd.bdate_range(start, periods=n_days)

    mkt = np.empty(n_days)
    sigma = 0.008
    for t in range(n_days):
        if rng.random() < 1 / 80:
            sigma = rng.choice([0.007, 0.011, 0.022], p=[0.45, 0.35, 0.20])
        mu = 0.0010 if sigma < 0.01 else (0.0006 if sigma < 0.015 else -0.0004)
        mkt[t] = mu + sigma * rng.standard_normal()

    beta = rng.uniform(0.6, 1.5, n)
    idio = rng.uniform(0.008, 0.020, n)
    drift = rng.uniform(0.0, 0.0006, n)
    px0 = rng.uniform(40, 300, n)

    out = {}
    for j, tk in enumerate(tickers):
        r = drift[j] + beta[j] * mkt + idio[j] * rng.standard_normal(n_days)
        close = px0[j] * np.exp(np.cumsum(r))
        prev = np.concatenate([[px0[j]], close[:-1]])
        open_ = prev * np.exp(0.002 * rng.standard_normal(n_days))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n_days)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n_days)))
        volume = (2e6 * np.exp(0.3 * rng.standard_normal(n_days)) * (1 + 20 * np.abs(r))).astype(int)
        out[tk] = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx
        )
    bench = pd.Series(100 * np.exp(np.cumsum(mkt)), index=idx, name="Benchmark")
    return out, bench


def load_yfinance(tickers, start, end=None, benchmark="SPY"):
    """Optional: real data from Yahoo Finance (pip install yfinance, internet lagbe)."""
    import yfinance as yf

    def _dl(tk):
        df = yf.download(tk, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    out = {tk: _dl(tk) for tk in tickers}
    bench = _dl(benchmark)["Close"].rename("Benchmark")
    return out, bench


def get_data(source="synthetic", tickers=None, start="2019-01-01", end=None, n_days=1500, seed=7):
    tickers = list(tickers or DEFAULT_TICKERS)
    if source == "yfinance":
        return load_yfinance(tickers, start, end)
    return generate_ohlcv(tickers, n_days=n_days, seed=seed, start=start)


def close_matrix(ohlcv):
    return pd.DataFrame({t: df["Close"] for t, df in ohlcv.items()}).dropna()
