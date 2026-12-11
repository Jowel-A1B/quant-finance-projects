"""Technical indicators implemented from scratch: SMA, EMA, RSI (Wilder), MACD, Bollinger Bands."""
import numpy as np
import pandas as pd


def sma(s, n):
    return s.rolling(n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    gain, loss = d.clip(lower=0), -d.clip(upper=0)
    ag = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    al = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + ag / al)


def macd(s, fast=12, slow=26, signal=9):
    line = ema(s, fast) - ema(s, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(s, n=20, k=2.0):
    mid = sma(s, n)
    sd = s.rolling(n).std()
    return mid, mid + k * sd, mid - k * sd


def add_indicators(close):
    df = pd.DataFrame({"Close": close})
    df["SMA50"], df["SMA200"] = sma(close, 50), sma(close, 200)
    df["EMA12"], df["EMA26"] = ema(close, 12), ema(close, 26)
    df["RSI"] = rsi(close)
    df["MACD"], df["MACD_signal"], df["MACD_hist"] = macd(close)
    df["BB_mid"], df["BB_up"], df["BB_low"] = bollinger(close)
    df["BB_pctB"] = (close - df["BB_low"]) / (df["BB_up"] - df["BB_low"])
    return df


def rsi_position(r, buy=30, exit_=55):
    """Long when RSI dips below `buy`, hold until RSI recovers above `exit_`."""
    pos = np.zeros(len(r))
    cur = 0.0
    for i, v in enumerate(r.values):
        if np.isnan(v):
            continue
        if cur == 0.0 and v < buy:
            cur = 1.0
        elif cur == 1.0 and v > exit_:
            cur = 0.0
        pos[i] = cur
    return pd.Series(pos, index=r.index)


def build_signals(ind):
    """Long/flat position series for each indicator + a combined confirmation rule."""
    warm = pd.Series(np.arange(len(ind)) >= 35, index=ind.index)  # let EMAs settle
    trend = (ind["SMA50"] > ind["SMA200"])
    macd_bull = (ind["MACD"] > ind["MACD_signal"]) & warm
    sig = pd.DataFrame(index=ind.index)
    sig["MA Cross 50/200"] = trend.astype(float)
    sig["MACD"] = macd_bull.astype(float)
    sig["RSI 30/55"] = rsi_position(ind["RSI"])
    sig["Combined (trend+MACD+RSI<70)"] = (trend & macd_bull & (ind["RSI"] < 70)).astype(float)
    return sig
