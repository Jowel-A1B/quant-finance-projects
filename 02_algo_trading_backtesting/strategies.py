"""Strategies: each maps a price series to a target position in [-1, 1].
Signals use only data up to day t; the backtester applies them from t+1."""
import numpy as np
import pandas as pd


def sma_crossover(prices, fast=20, slow=100):
    f, s = prices.rolling(fast).mean(), prices.rolling(slow).mean()
    pos = pd.Series(np.where(f > s, 1.0, -1.0), index=prices.index)
    return pos.where(s.notna(), 0.0)


def momentum(prices, lookback=120, skip=5):
    past = prices.shift(skip) / prices.shift(lookback) - 1
    return np.sign(past).fillna(0.0)


def mean_reversion(prices, window=20, entry_z=1.5, exit_z=0.25):
    z = (prices - prices.rolling(window).mean()) / prices.rolling(window).std()
    pos = np.zeros(len(prices))
    cur = 0.0
    for i, v in enumerate(z.values):
        if np.isnan(v):
            continue
        if cur == 0.0:
            if v > entry_z:
                cur = -1.0
            elif v < -entry_z:
                cur = 1.0
        elif abs(v) < exit_z:
            cur = 0.0
        pos[i] = cur
    return pd.Series(pos, index=prices.index)


def donchian(prices, entry=55, exit_=20):
    """Turtle-style channel breakout (long/short) with a shorter exit channel."""
    hi_e, lo_e = prices.rolling(entry).max().shift(1), prices.rolling(entry).min().shift(1)
    hi_x, lo_x = prices.rolling(exit_).max().shift(1), prices.rolling(exit_).min().shift(1)
    pos = np.zeros(len(prices))
    cur = 0.0
    for i, p in enumerate(prices.values):
        if np.isnan(hi_e.values[i]):
            continue
        if cur == 0.0:
            if p > hi_e.values[i]:
                cur = 1.0
            elif p < lo_e.values[i]:
                cur = -1.0
        elif cur == 1.0 and p < lo_x.values[i]:
            cur = 0.0
        elif cur == -1.0 and p > hi_x.values[i]:
            cur = 0.0
        pos[i] = cur
    return pd.Series(pos, index=prices.index)


def vol_target(position, prices, target_vol=0.15, window=20, max_lev=3.0):
    realised = prices.pct_change().rolling(window).std() * np.sqrt(252)
    return position * (target_vol / realised).clip(upper=max_lev).fillna(0.0)
