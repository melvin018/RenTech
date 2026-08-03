"""
risk.py — the pillar worth copying from RenTech: ruthless risk control.

Two building blocks:
- vol_target : scale a raw 0/1 position so the strategy targets a fixed
  annualized volatility. Caps leverage so calm and wild regimes don't
  produce wildly different risk.
- drawdown_stop : force flat after equity falls more than a threshold from
  its peak, re-entering only after recovery. A crude circuit breaker.

Applied to the *signal* before costs/backtest.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def vol_target(position: pd.Series, returns: pd.Series,
               target_vol: float = 0.15, lookback: int = 20,
               max_leverage: float = 2.0) -> pd.Series:
    """Scale position so realized vol ~ target_vol (annualized)."""
    realized = returns.rolling(lookback).std() * np.sqrt(TRADING_DAYS)
    scale = (target_vol / realized).clip(upper=max_leverage).fillna(0.0)
    return (position * scale).clip(lower=0.0, upper=max_leverage)


def drawdown_stop(position: pd.Series, returns: pd.Series,
                  max_dd: float = 0.20) -> pd.Series:
    """
    Zero out position once cumulative equity drops > max_dd from peak.
    Re-enter when a fresh signal appears after recovery. Iterative because
    the stop depends on the equity curve it produces.
    """
    pos = position.copy().values
    rets = returns.values
    equity, peak, blocked = 1.0, 1.0, False
    out = np.zeros_like(pos)
    for i in range(len(pos)):
        if blocked and pos[i] == 0:      # wait for flat signal to reset
            blocked = False
        out[i] = 0.0 if blocked else pos[i]
        equity *= (1 + out[i] * rets[i])
        peak = max(peak, equity)
        if equity / peak - 1 < -max_dd:
            blocked = True
    return pd.Series(out, index=position.index)
