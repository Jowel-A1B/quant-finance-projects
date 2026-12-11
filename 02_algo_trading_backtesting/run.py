"""Project 2: Algorithmic Trading Strategy & Backtesting.

Usage:
    python run.py
    python run.py --source yfinance --tickers AAPL MSFT --start 2018-01-01 --focus AAPL
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import get_data, close_matrix, DEFAULT_TICKERS
from strategies import sma_crossover, momentum, mean_reversion, donchian, vol_target
from backtest import backtest, compute_stats

pd.options.display.float_format = "{:.3f}".format
OUT = "outputs"

STRATS = {
    "SMA 20/100": lambda p: sma_crossover(p, 20, 100),
    "Momentum 120d": lambda p: momentum(p, 120, 5),
    "MeanRev z20": lambda p: mean_reversion(p, 20, 1.5, 0.25),
    "Donchian 55/20": lambda p: donchian(p, 55, 20),
}


def walk_forward(prices, cost, train=500, test=125):
    """Rolling re-optimisation of SMA (fast, slow): pick best Sharpe on train, trade it on the next test window."""
    grid = [(f, s) for f in (10, 20, 30, 50) for s in (60, 100, 150, 200) if f < s]
    rets = {g: backtest(prices, sma_crossover(prices, *g), cost).returns for g in grid}

    def sharpe(r):
        sd = r.std()
        return r.mean() / sd if sd > 0 else -9

    oos, chosen, start = [], [], 0
    while start + train + test <= len(prices):
        tr = slice(start, start + train)
        te = slice(start + train, start + train + test)
        best = max(grid, key=lambda g: sharpe(rets[g].iloc[tr]))
        oos.append(rets[best].iloc[te])
        chosen.append((prices.index[start + train].date(), best))
        start += test
    return pd.concat(oos), chosen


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
    closes = close_matrix(ohlcv)
    focus = args.focus or closes.columns[0]

    # --- 1. Sharpe matrix: strategy x ticker ---
    sharpe = pd.DataFrame(index=list(STRATS) + ["Buy & Hold"], columns=closes.columns, dtype=float)
    for tk in closes.columns:
        p = closes[tk]
        for name, fn in STRATS.items():
            sharpe.loc[name, tk] = backtest(p, fn(p), args.cost_bps).stats["Sharpe"]
        sharpe.loc["Buy & Hold", tk] = backtest(p, pd.Series(1.0, index=p.index), 0.0).stats["Sharpe"]
    sharpe["Average"] = sharpe.mean(axis=1)
    print(f"=== Sharpe ratio by strategy and stock (cost {args.cost_bps} bps) ===")
    print(sharpe.to_string())
    sharpe.to_csv(os.path.join(OUT, "sharpe_matrix.csv"))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(sharpe.values, cmap="RdYlGn", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(sharpe.shape[1]))
    ax.set_xticklabels(sharpe.columns)
    ax.set_yticks(range(sharpe.shape[0]))
    ax.set_yticklabels(sharpe.index)
    for i in range(sharpe.shape[0]):
        for j in range(sharpe.shape[1]):
            ax.text(j, i, f"{sharpe.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="Sharpe")
    ax.set_title("Sharpe ratio heatmap")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sharpe_heatmap.png"), dpi=130)
    plt.close(fig)

    # --- 2. Detailed report on the focus stock ---
    p = closes[focus]
    runs = [backtest(p, pd.Series(1.0, index=p.index), 0.0, "Buy & Hold")]
    for name, fn in STRATS.items():
        runs.append(backtest(p, fn(p), args.cost_bps, name))
        runs.append(backtest(p, vol_target(fn(p), p), args.cost_bps, name + " +VolTgt"))
    perf = pd.DataFrame({r.name: r.stats for r in runs}).T
    trades = pd.DataFrame({r.name: r.trades for r in runs}).T
    print(f"\n=== {focus}: performance ===")
    print(perf.to_string())
    print(f"\n=== {focus}: trade statistics ===")
    print(trades.to_string())
    perf.join(trades).to_csv(os.path.join(OUT, f"{focus}_performance.csv"))

    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for r in runs:
        if "VolTgt" not in r.name:
            ax[0].plot(r.equity, label=r.name, lw=1.3)
            ax[1].plot(r.equity / r.equity.cummax() - 1, label=r.name, lw=1)
    ax[0].set_title(f"{focus}: equity curves (growth of 1)")
    ax[1].set_title("Drawdowns")
    ax[0].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{focus}_equity.png"), dpi=130)
    plt.close(fig)

    # --- 3. Walk-forward optimisation ---
    oos, chosen = walk_forward(p, args.cost_bps)
    bh = p.pct_change().loc[oos.index]
    wf, bhs = compute_stats(oos), compute_stats(bh)
    print(f"\n=== {focus}: walk-forward SMA (train 500d / test 125d) ===")
    print(pd.DataFrame({"Walk-forward OOS": wf, "Buy & Hold (same period)": bhs}).to_string())
    print("Chosen parameters per window:", [f"{d}: {g}" for d, g in chosen])

    fig, ax = plt.subplots(figsize=(10, 5))
    (1 + oos).cumprod().plot(ax=ax, label="Walk-forward SMA (OOS)")
    (1 + bh).cumprod().plot(ax=ax, label="Buy & Hold")
    ax.set_title(f"{focus}: walk-forward out-of-sample equity")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{focus}_walk_forward.png"), dpi=130)
    plt.close(fig)
    print(f"\nOutputs saved in ./{OUT}/")


if __name__ == "__main__":
    main()
