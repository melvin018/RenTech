"""
signals.py — pure signal generators.

Each returns a *position* series (0 = flat, 1 = long; fractional allowed)
indexed like the input prices. Kept separate from backtesting so the same
signal can be reused inside walk-forward validation with different params.

Signals are shifted by the caller (backtest applies yesterday's signal to
today's return) to avoid look-ahead bias.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def sma_signal(prices: pd.Series, fast: int = 20, slow: int = 50) -> pd.Series:
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    return (fast_ma > slow_ma).astype(float)


def rsi_signal(prices: pd.Series, window: int = 14,
               low: int = 30, high: int = 70) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    pos = pd.Series(np.where(rsi < low, 1.0, np.where(rsi > high, 0.0, np.nan)),
                    index=prices.index)
    return pos.ffill().fillna(0.0)


# registry so validation.py can look up a signal + its param grid by name
REGISTRY = {
    "sma": {
        "fn": sma_signal,
        "grid": {"fast": [5, 10, 20, 30], "slow": [50, 100, 150, 200]},
    },
    "rsi": {
        "fn": rsi_signal,
        "grid": {"window": [7, 14, 21], "low": [20, 30], "high": [70, 80]},
    },
}
