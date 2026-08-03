"""
costs.py — realistic transaction costs.

Applied per unit of *turnover* (change in position). Without this,
intraday and high-turnover backtests look far better than reality —
this is the single most common way retail backtests lie.

Costs (round-trip is charged as you enter AND exit via turnover):
- commission_bps : broker commission in basis points of traded notional
- spread_bps     : half-spread you cross on each trade
- slippage_bps   : extra market-impact / adverse-fill assumption

Defaults are deliberately conservative for retail. Tune to your broker
and instrument; if a strategy only works at zero cost, it doesn't work.
"""
from __future__ import annotations
import pandas as pd


def apply_costs(position: pd.Series, gross_returns: pd.Series,
                commission_bps: float = 1.0,
                spread_bps: float = 2.0,
                slippage_bps: float = 1.0) -> pd.Series:
    """
    position       : position series (shifted; what you hold into each period)
    gross_returns  : asset returns aligned to position
    returns net strategy returns after costs.
    """
    per_trade_bps = commission_bps + spread_bps + slippage_bps
    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * (per_trade_bps / 1e4)
    gross = position * gross_returns
    return gross - cost
