"""Vectorised backtester, performance metrics and trade statistics."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

TD = 252


@dataclass
class Result:
    name: str
    returns: pd.Series
    equity: pd.Series
    position: pd.Series
    stats: dict
    trades: dict


def backtest(prices, position, cost_bps=5.0, name="strategy"):
    """Position decided at close t is held over t+1 (no look-ahead).
    cost_bps is charged per unit of turnover (commission + slippage)."""
    ret = prices.pct_change().fillna(0.0)
    held = position.shift(1).fillna(0.0)
    turnover = held.diff().abs().fillna(held.abs())
    strat = held * ret - turnover * cost_bps / 1e4
    equity = (1 + strat).cumprod()
    return Result(name, strat, equity, held, compute_stats(strat, turnover), trade_stats(held, strat))


def compute_stats(ret, turnover=None):
    equity = (1 + ret).cumprod()
    years = len(ret) / TD
    cagr = equity.iloc[-1] ** (1 / years) - 1 if equity.iloc[-1] > 0 else -1.0
    sd = ret.std()
    dd = (equity / equity.cummax() - 1).min()
    return {
        "CAGR": cagr,
        "Vol": sd * np.sqrt(TD),
        "Sharpe": ret.mean() / sd * np.sqrt(TD) if sd > 0 else 0.0,
        "MaxDD": dd,
        "Calmar": cagr / abs(dd) if dd < 0 else np.nan,
        "Turnover/yr": turnover.sum() / years if turnover is not None else np.nan,
    }


def trade_stats(held, strat_ret):
    sign = np.sign(held)
    active = sign != 0
    if not active.any():
        return {"Trades": 0, "Win%": np.nan, "AvgTrade": np.nan, "BestTrade": np.nan, "WorstTrade": np.nan}
    trade_id = ((sign != sign.shift()) | (sign.shift() == 0)).cumsum()
    tr = strat_ret[active].groupby(trade_id[active]).apply(lambda x: (1 + x).prod() - 1)
    return {
        "Trades": int(len(tr)),
        "Win%": float((tr > 0).mean()),
        "AvgTrade": float(tr.mean()),
        "BestTrade": float(tr.max()),
        "WorstTrade": float(tr.min()),
    }
