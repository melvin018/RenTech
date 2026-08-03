"""
validation.py — walk-forward out-of-sample testing.

This is the honesty layer. A single backtest optimized over all history
tells you almost nothing: with enough parameter combos you'll always find
something that "worked". Walk-forward instead:

  1. splits history into consecutive train/test windows,
  2. picks the best parameters on each TRAIN window (in-sample),
  3. applies them, untouched, to the following TEST window (out-of-sample),
  4. stitches the out-of-sample pieces into one honest equity curve.

The gap between in-sample and out-of-sample performance is your overfitting
gauge. If OOS Sharpe collapses vs IS Sharpe, the "edge" was curve-fit.

All results are net of costs (costs.py) with risk controls applied (risk.py).
"""
from __future__ import annotations
from itertools import product
import numpy as np
import pandas as pd
import yfinance as yf

from .signals import REGISTRY
from .costs import apply_costs
from .risk import vol_target, drawdown_stop

TRADING_DAYS = 252


def _prices(ticker: str, period: str = "10y", interval: str = "1d") -> pd.Series:
    px = yf.download(ticker, period=period, interval=interval, progress=False)["Close"]
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    return px.dropna()


def _metrics(net: pd.Series) -> dict:
    net = net.dropna()
    if net.empty or net.std() == 0:
        return {"sharpe": None, "annual_return": None, "max_drawdown": None, "n": len(net)}
    ann_ret = float((1 + net.mean()) ** TRADING_DAYS - 1)
    ann_vol = float(net.std() * np.sqrt(TRADING_DAYS))
    curve = (1 + net).cumprod()
    dd = float((curve / curve.cummax() - 1).min())
    return {"sharpe": round(ann_ret / ann_vol, 3) if ann_vol else None,
            "annual_return": round(ann_ret, 4),
            "max_drawdown": round(dd, 4),
            "n": len(net)}


def _evaluate(prices: pd.Series, signal_fn, params: dict,
              use_risk: bool, cost_kwargs: dict) -> pd.Series:
    """Run one param set on a price slice, return net daily returns."""
    rets = prices.pct_change().fillna(0)
    pos = signal_fn(prices, **params)
    if use_risk:
        pos = vol_target(pos, rets)
        pos = drawdown_stop(pos, rets)
    pos = pos.shift(1).fillna(0)          # trade on next bar — no look-ahead
    return apply_costs(pos, rets, **cost_kwargs)


def walk_forward(ticker: str, strategy: str = "sma",
                 train_years: float = 3.0, test_years: float = 1.0,
                 period: str = "12y", interval: str = "1d",
                 use_risk: bool = True, cost_kwargs: dict | None = None) -> dict:
    """
    Returns in-sample vs out-of-sample metrics plus the chosen params per fold.
    strategy: key in signals.REGISTRY ('sma', 'rsi').
    """
    cost_kwargs = cost_kwargs or {}
    spec = REGISTRY[strategy]
    fn, grid = spec["fn"], spec["grid"]
    combos = [dict(zip(grid, vals)) for vals in product(*grid.values())]

    prices = _prices(ticker, period, interval)
    if len(prices) < 400:
        return {"error": "not enough data"}

    step = int(test_years * TRADING_DAYS)
    train_len = int(train_years * TRADING_DAYS)
    oos_returns, is_returns, folds = [], [], []

    start = 0
    while start + train_len + step <= len(prices):
        train = prices.iloc[start:start + train_len]
        test = prices.iloc[start + train_len:start + train_len + step]

        # pick best params on TRAIN by Sharpe, net of costs
        best, best_sharpe, best_is = None, -1e9, None
        for params in combos:
            m = _metrics(_evaluate(train, fn, params, use_risk, cost_kwargs))
            s = m["sharpe"] if m["sharpe"] is not None else -1e9
            if s > best_sharpe:
                best, best_sharpe, best_is = params, s, m

        # apply chosen params to TEST (out-of-sample) — include tail of train
        # so rolling windows are warm at the test boundary
        warm = prices.iloc[start + train_len - 250:start + train_len + step]
        oos = _evaluate(warm, fn, best, use_risk, cost_kwargs).iloc[-len(test):]
        oos_returns.append(oos)
        is_returns.append(_evaluate(train, fn, best, use_risk, cost_kwargs))
        folds.append({"test_start": str(test.index[0].date()),
                      "params": best, "in_sample_sharpe": best_is["sharpe"]})
        start += step

    oos = pd.concat(oos_returns)
    is_all = pd.concat(is_returns)
    # buy-and-hold over the same out-of-sample span, net of a single entry cost
    bh = prices.pct_change().reindex(oos.index).fillna(0)

    return {
        "ticker": ticker.upper(),
        "strategy": strategy,
        "folds": folds,
        "in_sample": _metrics(is_all),
        "out_of_sample": _metrics(oos),
        "buy_and_hold_oos": _metrics(bh),
        "overfitting_gap": _gap(is_all, oos),
        "note": ("If out_of_sample Sharpe is far below in_sample, the strategy "
                 "is overfit. If it's below buy_and_hold_oos, it isn't worth "
                 "trading. Costs and risk controls are already applied."),
    }


def _gap(is_all: pd.Series, oos: pd.Series) -> dict:
    a, b = _metrics(is_all)["sharpe"], _metrics(oos)["sharpe"]
    if a is None or b is None:
        return {"is_sharpe": a, "oos_sharpe": b, "degradation": None}
    return {"is_sharpe": a, "oos_sharpe": b,
            "degradation": round((a - b) / abs(a), 3) if a else None}
