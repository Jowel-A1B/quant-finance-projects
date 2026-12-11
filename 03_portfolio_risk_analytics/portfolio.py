"""Project 3: Portfolio Performance & Risk Analytics.

Usage:
    python portfolio.py
    python portfolio.py --weights AAPL=0.3,MSFT=0.3,JPM=0.2,XOM=0.2
    python portfolio.py --source yfinance --weights AAPL=0.5,MSFT=0.5 --start 2020-01-01
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import get_data, close_matrix

pd.options.display.float_format = "{:.4f}".format
OUT = "outputs"
TD = 252
DEFAULT_WEIGHTS = {"AAPL": 0.20, "MSFT": 0.20, "GOOGL": 0.15, "AMZN": 0.10,
                   "JPM": 0.10, "XOM": 0.10, "JNJ": 0.10, "TSLA": 0.05}


def parse_weights(s):
    if not s:
        return DEFAULT_WEIGHTS
    w = {kv.split("=")[0].strip().upper(): float(kv.split("=")[1]) for kv in s.split(",")}
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()}


def ann_return(r):
    return (1 + r).prod() ** (TD / len(r)) - 1


def max_drawdown(r):
    eq = (1 + r).cumprod()
    return (eq / eq.cummax() - 1).min()


def perf_metrics(r, bench, rf):
    ex = r - rf / TD
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(TD)
    beta = np.cov(r, bench)[0, 1] / bench.var()
    alpha = (r.mean() - rf / TD - beta * (bench.mean() - rf / TD)) * TD
    te = (r - bench).std() * np.sqrt(TD)
    mdd = max_drawdown(r)
    return {
        "Ann.Return": ann_return(r),
        "Ann.Vol": r.std() * np.sqrt(TD),
        "Sharpe": ex.mean() / r.std() * np.sqrt(TD),
        "Sortino": ex.mean() * TD / downside,
        "MaxDD": mdd,
        "Calmar": ann_return(r) / abs(mdd),
        "Beta": beta,
        "Alpha (ann.)": alpha,
        "Tracking Error": te,
        "Info Ratio": (ann_return(r) - ann_return(bench)) / te if te > 0 else float("nan"),
    }


def var_cvar(r, level=0.95):
    q = np.percentile(r, (1 - level) * 100)
    return -q, -r[r <= q].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "yfinance"], default="synthetic")
    ap.add_argument("--weights", default=None, help="e.g. AAPL=0.4,MSFT=0.6")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--rf", type=float, default=0.02, help="annual risk-free rate")
    ap.add_argument("--value", type=float, default=100000, help="portfolio value for VaR in currency")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    weights = parse_weights(args.weights)
    tickers = list(weights)
    ohlcv, bench_px = get_data(args.source, tickers, args.start)
    closes = close_matrix(ohlcv)
    rets = closes.pct_change().dropna()
    bench = bench_px.pct_change().reindex(rets.index).dropna()
    rets = rets.loc[bench.index]
    w = np.array([weights[t] for t in rets.columns])

    port = pd.Series(rets.values @ w, index=rets.index, name="Portfolio")  # constant weights (daily rebalanced)

    # --- performance ---
    table = pd.DataFrame({"Portfolio": perf_metrics(port, bench, args.rf),
                          "Benchmark": perf_metrics(bench, bench, args.rf)})
    print("=== Performance & risk-adjusted metrics ===")
    print(table.to_string())

    # --- VaR / CVaR ---
    mu_vec, cov = rets.mean().values, rets.cov().values
    sims = np.random.default_rng(0).multivariate_normal(mu_vec, cov, 20000) @ w
    rows = {}
    for lvl, z in ((0.95, 1.645), (0.99, 2.326)):
        h_var, h_cvar = var_cvar(port, lvl)
        p_var = -(port.mean() - z * port.std())
        m_var, m_cvar = var_cvar(pd.Series(sims), lvl)
        rows[f"{int(lvl * 100)}%"] = {
            "Hist VaR": h_var, "Hist CVaR": h_cvar, "Parametric VaR": p_var,
            "MonteCarlo VaR": m_var, "MonteCarlo CVaR": m_cvar,
            "Hist VaR 10d (sqrt-t)": h_var * np.sqrt(10),
            "Hist VaR ($, 1d)": h_var * args.value,
        }
    var_table = pd.DataFrame(rows)
    print("\n=== 1-day Value at Risk (as % of portfolio unless noted) ===")
    print(var_table.to_string())

    # --- risk contribution ---
    cov_a = rets.cov().values * TD
    pvar = w @ cov_a @ w
    rc = w * (cov_a @ w) / pvar
    contrib = pd.DataFrame({"Weight": w, "Risk Contribution": rc}, index=rets.columns)
    print("\n=== Risk contribution ===")
    print(contrib.to_string())
    print("\nWorst 5 days:")
    print(port.nsmallest(5).to_string())

    # --- efficient frontier (random portfolios) ---
    rng = np.random.default_rng(1)
    W = rng.dirichlet(np.ones(len(w)), 20000)
    mu_a = rets.mean().values * TD
    pr = W @ mu_a
    pv = np.sqrt(np.einsum("ij,jk,ik->i", W, cov_a, W))
    ps = (pr - args.rf) / pv
    i_max, i_min = ps.argmax(), pv.argmin()
    print("\nApprox. max-Sharpe portfolio:", {t: round(float(x), 3) for t, x in zip(rets.columns, W[i_max])})
    print("Approx. min-vol portfolio   :", {t: round(float(x), 3) for t, x in zip(rets.columns, W[i_min])})

    # --- dashboard ---
    fig, ax = plt.subplots(3, 2, figsize=(14, 13))
    (1 + port).cumprod().plot(ax=ax[0, 0], label="Portfolio")
    (1 + bench).cumprod().plot(ax=ax[0, 0], label="Benchmark")
    ax[0, 0].set_title("Cumulative growth of 1")
    ax[0, 0].legend()

    eq = (1 + port).cumprod()
    dd = eq / eq.cummax() - 1
    ax[0, 1].fill_between(dd.index, dd.values, 0, color="#d6453d", alpha=0.6)
    ax[0, 1].set_title(f"Drawdown (max {dd.min():.1%})")

    ax[1, 0].hist(port, bins=60, alpha=0.7)
    v95, c95 = var_cvar(port, 0.95)
    ax[1, 0].axvline(-v95, color="orange", lw=2, label=f"VaR 95% {v95:.2%}")
    ax[1, 0].axvline(-c95, color="red", lw=2, label=f"CVaR 95% {c95:.2%}")
    ax[1, 0].set_title("Daily return distribution")
    ax[1, 0].legend()

    roll_sh = (port - args.rf / TD).rolling(126).mean() / port.rolling(126).std() * np.sqrt(TD)
    roll_sh.plot(ax=ax[1, 1])
    ax[1, 1].axhline(0, color="gray", lw=0.8)
    ax[1, 1].set_title("Rolling 126-day Sharpe")

    x = np.arange(len(contrib))
    ax[2, 0].bar(x - 0.2, contrib["Weight"], 0.4, label="Weight")
    ax[2, 0].bar(x + 0.2, contrib["Risk Contribution"], 0.4, label="Risk contribution")
    ax[2, 0].set_xticks(x)
    ax[2, 0].set_xticklabels(contrib.index)
    ax[2, 0].set_title("Capital weight vs risk contribution")
    ax[2, 0].legend()

    sc = ax[2, 1].scatter(pv, pr, c=ps, s=4, cmap="viridis")
    ax[2, 1].scatter(pv[i_max], pr[i_max], marker="*", s=250, c="red", label="Max Sharpe")
    ax[2, 1].scatter(pv[i_min], pr[i_min], marker="D", s=80, c="orange", label="Min vol")
    ax[2, 1].scatter(np.sqrt(pvar), w @ mu_a, marker="X", s=140, c="black", label="Your portfolio")
    ax[2, 1].set_xlabel("Volatility")
    ax[2, 1].set_ylabel("Expected return")
    ax[2, 1].set_title("Random-portfolio efficient frontier")
    ax[2, 1].legend()
    fig.colorbar(sc, ax=ax[2, 1], label="Sharpe")
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "risk_dashboard.png"), dpi=120)
    plt.close(fig)

    table.to_csv(os.path.join(OUT, "performance_metrics.csv"))
    var_table.to_csv(os.path.join(OUT, "var_table.csv"))
    contrib.to_csv(os.path.join(OUT, "risk_contribution.csv"))
    print(f"\nOutputs saved in ./{OUT}/")


if __name__ == "__main__":
    main()
