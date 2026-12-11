"""Project 1: Stock Market Data Analysis & Visualization.

Usage:
    python analysis.py                              # synthetic data
    python analysis.py --source yfinance --tickers AAPL MSFT NVDA --start 2020-01-01
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import get_data, close_matrix, DEFAULT_TICKERS

OUT = "outputs"
TD = 252
pd.options.display.float_format = "{:.3f}".format


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=130)
    plt.close(fig)


def summary_table(closes):
    r = closes.pct_change().dropna()
    return pd.DataFrame({
        "Total Return": closes.iloc[-1] / closes.iloc[0] - 1,
        "Ann.Return": r.mean() * TD,
        "Ann.Vol": r.std() * np.sqrt(TD),
        "Sharpe": r.mean() / r.std() * np.sqrt(TD),
        "Skew": r.skew(),
        "Kurtosis": r.kurt(),
        "MaxDD": (closes / closes.cummax() - 1).min(),
        "Best Day": r.max(),
        "Worst Day": r.min(),
    })


def plot_normalized(closes):
    fig, ax = plt.subplots(figsize=(11, 6))
    (closes / closes.iloc[0] * 100).plot(ax=ax, lw=1.2)
    ax.set_title("Price performance (rebased to 100)")
    ax.set_ylabel("Index level")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, fontsize=8)
    save(fig, "01_normalized_prices.png")


def plot_candles(df, ticker, n=120):
    sma20, sma50 = df["Close"].rolling(20).mean(), df["Close"].rolling(50).mean()
    d, s20, s50 = df.tail(n), sma20.tail(n), sma50.tail(n)
    x = np.arange(len(d))
    up = (d["Close"] >= d["Open"]).values
    colors = np.where(up, "#2e9e5b", "#d6453d")
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.vlines(x, d["Low"], d["High"], colors=colors, lw=1)
    body = (d["Close"] - d["Open"]).abs().clip(lower=1e-6)
    ax.bar(x, body, bottom=np.minimum(d["Open"], d["Close"]), color=colors, width=0.7)
    ax.plot(x, s20.values, lw=1.2, label="SMA 20")
    ax.plot(x, s50.values, lw=1.2, label="SMA 50")
    ax.set_title(f"{ticker} candlestick (last {n} days)")
    ax.legend()
    ax.grid(alpha=0.3)
    axv.bar(x, d["Volume"], color=colors, width=0.7)
    axv.set_ylabel("Volume")
    ticks = list(range(0, len(d), 20))
    axv.set_xticks(ticks)
    axv.set_xticklabels([d.index[i].strftime("%Y-%m-%d") for i in ticks], rotation=30)
    save(fig, "02_candlestick.png")


def plot_corr(closes):
    corr = closes.pct_change().dropna().corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Daily return correlation")
    save(fig, "03_correlation_heatmap.png")
    return corr


def plot_rolling_vol(closes):
    vol = closes.pct_change().rolling(60).std() * np.sqrt(TD)
    fig, ax = plt.subplots(figsize=(11, 5))
    vol.plot(ax=ax, lw=1)
    ax.set_title("Rolling 60-day annualised volatility")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, fontsize=8)
    save(fig, "04_rolling_volatility.png")


def plot_distribution(closes, ticker):
    r = closes[ticker].pct_change().dropna()
    mu, sd = r.mean(), r.std()
    xs = np.linspace(r.min(), r.max(), 300)
    pdf = np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(r, bins=60, density=True, alpha=0.6, label="Actual returns")
    ax.plot(xs, pdf, "r", lw=2, label="Normal fit")
    ax.set_title(f"{ticker} daily return distribution (skew {r.skew():.2f}, excess kurtosis {r.kurt():.2f})")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "05_return_distribution.png")


def plot_monthly_heatmap(closes, ticker):
    c = closes[ticker]
    m = c.groupby([c.index.year, c.index.month]).last().pct_change().unstack()
    m = m.reindex(columns=range(1, 13))
    lim = np.nanmax(np.abs(m.values))
    fig, ax = plt.subplots(figsize=(11, 4 + 0.3 * len(m)))
    im = ax.imshow(m.values, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels(m.index)
    for i in range(m.shape[0]):
        for j in range(12):
            v = m.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v * 100:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="Monthly return")
    ax.set_title(f"{ticker} monthly returns (%)")
    save(fig, "06_monthly_returns_heatmap.png")


def plot_risk_return(summary):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(summary["Ann.Vol"], summary["Ann.Return"], s=80)
    for t, row in summary.iterrows():
        ax.annotate(t, (row["Ann.Vol"], row["Ann.Return"]), xytext=(5, 5), textcoords="offset points")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised return")
    ax.set_title("Risk vs return")
    ax.grid(alpha=0.3)
    save(fig, "07_risk_return.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "yfinance"], default="synthetic")
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--focus", default=None, help="ticker for candlestick/distribution/monthly charts")
    args = ap.parse_args()

    ohlcv, _ = get_data(args.source, args.tickers, args.start, args.end)
    closes = close_matrix(ohlcv)
    focus = args.focus or closes.columns[0]

    summary = summary_table(closes)
    os.makedirs(OUT, exist_ok=True)
    summary.to_csv(os.path.join(OUT, "summary_stats.csv"))
    print("=== Summary statistics ===")
    print(summary.to_string())

    plot_normalized(closes)
    plot_candles(ohlcv[focus], focus)
    corr = plot_corr(closes)
    plot_rolling_vol(closes)
    plot_distribution(closes, focus)
    plot_monthly_heatmap(closes, focus)
    plot_risk_return(summary)

    # quick insights
    pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    print("\n=== Key insights ===")
    print(f"Best performer   : {summary['Total Return'].idxmax()} ({summary['Total Return'].max():.1%})")
    print(f"Worst performer  : {summary['Total Return'].idxmin()} ({summary['Total Return'].min():.1%})")
    print(f"Most volatile    : {summary['Ann.Vol'].idxmax()} ({summary['Ann.Vol'].max():.1%})")
    print(f"Best Sharpe      : {summary['Sharpe'].idxmax()} ({summary['Sharpe'].max():.2f})")
    print(f"Highest corr pair: {pairs.idxmax()} ({pairs.max():.2f})")
    print(f"Lowest corr pair : {pairs.idxmin()} ({pairs.min():.2f})")
    print(f"\nCharts saved in ./{OUT}/")


if __name__ == "__main__":
    main()
