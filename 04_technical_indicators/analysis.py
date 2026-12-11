"""Project 4: Technical Indicator Analysis (RSI, MACD & Moving Average).

Usage:
    python analysis.py
    python analysis.py --source yfinance --tickers AAPL MSFT TSLA --start 2018-01-01 --focus AAPL
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import get_data, DEFAULT_TICKERS
from indicators import add_indicators, build_signals

pd.options.display.float_format = "{:.3f}".format
OUT = "outputs"
TD = 252


def run_backtest(close, pos, cost_bps=5.0):
    ret = close.pct_change().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    turn = held.diff().abs().fillna(held.abs())
    r = held * ret - turn * cost_bps / 1e4
    eq = (1 + r).cumprod()
    yrs = len(r) / TD
    sd = r.std()
    return r, eq, {
        "CAGR": eq.iloc[-1] ** (1 / yrs) - 1,
        "Vol": sd * np.sqrt(TD),
        "Sharpe": r.mean() / sd * np.sqrt(TD) if sd > 0 else 0.0,
        "MaxDD": (eq / eq.cummax() - 1).min(),
        "Entries": int(((held > 0) & (held.shift(1).fillna(0) == 0)).sum()),
        "Exposure": float((held > 0).mean()),
    }


def plot_dashboard(ind, ticker, n=500):
    d = ind.tail(n)
    trend = ind["SMA50"] > ind["SMA200"]
    golden = (trend & ~trend.shift(1, fill_value=False)).tail(n)
    death = (~trend & trend.shift(1, fill_value=False)).tail(n)

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(13, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 1.3]})
    a1.plot(d.index, d["Close"], color="black", lw=1.1, label="Close")
    a1.plot(d.index, d["SMA50"], lw=1.2, label="SMA 50")
    a1.plot(d.index, d["SMA200"], lw=1.2, label="SMA 200")
    a1.fill_between(d.index, d["BB_low"], d["BB_up"], alpha=0.12, label="Bollinger (20,2)")
    a1.scatter(d.index[golden.values], d["Close"][golden], marker="^", s=120, c="green", zorder=5, label="Golden cross")
    a1.scatter(d.index[death.values], d["Close"][death], marker="v", s=120, c="red", zorder=5, label="Death cross")
    a1.set_title(f"{ticker}: price, moving averages & Bollinger Bands")
    a1.legend(ncol=3, fontsize=8)

    a2.plot(d.index, d["MACD"], label="MACD")
    a2.plot(d.index, d["MACD_signal"], label="Signal")
    a2.bar(d.index, d["MACD_hist"], color=np.where(d["MACD_hist"] >= 0, "#2e9e5b", "#d6453d"), width=1.0)
    a2.axhline(0, color="gray", lw=0.8)
    a2.set_title("MACD (12, 26, 9)")
    a2.legend(fontsize=8)

    a3.plot(d.index, d["RSI"], color="purple")
    a3.axhline(70, color="red", ls="--", lw=0.8)
    a3.axhline(30, color="green", ls="--", lw=0.8)
    a3.fill_between(d.index, 70, 100, color="red", alpha=0.08)
    a3.fill_between(d.index, 0, 30, color="green", alpha=0.08)
    a3.set_ylim(0, 100)
    a3.set_title("RSI (14)")
    for a in (a1, a2, a3):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{ticker}_indicator_dashboard.png"), dpi=130)
    plt.close(fig)


def latest_signal_table(ohlcv):
    rows = {}
    for tk, df in ohlcv.items():
        ind = add_indicators(df["Close"]).iloc[-1]
        rsi_state = "Overbought" if ind["RSI"] > 70 else "Oversold" if ind["RSI"] < 30 else "Neutral"
        trend = "Uptrend (50>200)" if ind["SMA50"] > ind["SMA200"] else "Downtrend (50<200)"
        macd_state = "Bullish" if ind["MACD"] > ind["MACD_signal"] else "Bearish"
        score = int(ind["SMA50"] > ind["SMA200"]) + int(ind["MACD"] > ind["MACD_signal"]) + int(30 <= ind["RSI"] < 70)
        rows[tk] = {"Close": ind["Close"], "RSI": ind["RSI"], "RSI state": rsi_state, "MACD state": macd_state,
                    "Trend": trend, "%B": ind["BB_pctB"], "Bull score (0-3)": score}
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "yfinance"], default="synthetic")
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--focus", default=None)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    ohlcv, _ = get_data(args.source, args.tickers, args.start)
    focus = args.focus or next(iter(ohlcv))
    close = ohlcv[focus]["Close"]
    ind = add_indicators(close)
    plot_dashboard(ind, focus)

    sig = build_signals(ind)
    stats, curves = {}, {}
    _, eq, st = run_backtest(close, pd.Series(1.0, index=close.index), 0.0)
    stats["Buy & Hold"], curves["Buy & Hold"] = st, eq
    for name in sig:
        _, eq, st = run_backtest(close, sig[name], args.cost_bps)
        stats[name], curves[name] = st, eq
    perf = pd.DataFrame(stats).T
    print(f"=== {focus}: indicator strategy backtest (long/flat, cost {args.cost_bps} bps) ===")
    print(perf.to_string())
    perf.to_csv(os.path.join(OUT, f"{focus}_indicator_backtest.csv"))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for k, v in curves.items():
        ax.plot(v, label=k, lw=1.3)
    ax.set_title(f"{focus}: indicator strategies vs buy & hold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{focus}_indicator_equity.png"), dpi=130)
    plt.close(fig)

    table = latest_signal_table(ohlcv)
    print("\n=== Latest indicator readings, all stocks ===")
    print(table.to_string())
    table.to_csv(os.path.join(OUT, "latest_signals.csv"))
    print(f"\nOutputs saved in ./{OUT}/")


if __name__ == "__main__":
    main()
