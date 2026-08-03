# FinAgent — a modular financial analyst agent

A Claude-powered agent that fetches real market data and filings, runs
quantitative analysis, and writes it up. Covers the five areas you asked for:
fundamentals/valuation, filings & earnings summarization, portfolio/risk,
financial modeling, and trading-strategy research (backtesting).

## How it works

```
          you ─▶ agent.py (Claude tool-use loop)
                     │  decides which tool to call
                     ▼
        ┌────────────┴─────────────────────────────┐
        ▼            ▼            ▼          ▼        ▼
   market_data   valuation    filings   portfolio  backtest
   (prices,      (ratios,     (SEC       (risk,     (signals,
    fundamentals) DCF, comps)  EDGAR)     Sharpe)    backtests)
```

The model never invents numbers: it calls a tool, you run it locally, the
result goes back into the conversation, and it reasons over real data.

## The five capabilities

1. **Fundamentals & valuation** — `get_quote`, `get_financials`, `key_ratios`,
   `dcf`, `comps`. Ratios, a two-stage DCF, and a peer-multiples table.
2. **Filings & earnings** — `list_filings`, `fetch_filing_text` pull 10-K/10-Q/8-K
   from SEC EDGAR; Claude summarizes the risk factors, MD&A, guidance, etc.
3. **Portfolio & risk** — `asset_stats`, `portfolio_risk`: annualized return,
   volatility, Sharpe, max drawdown, covariance-based portfolio vol.
4. **Financial models** — the `valuation` + `portfolio` helpers are the model
   engine; have the agent write results to xlsx for a deliverable.
5. **Trading agents** — `backtest.py` turns rules into signals, backtests them
   on history, and reports Sharpe / drawdown / vs. buy-and-hold.

## The honesty layer (read this before trusting any backtest)

A single backtest optimized over all history is nearly worthless — with enough
parameter combos you always find something that "worked". Four modules exist to
stop you fooling yourself:

- **signals.py** — pure signal generators + parameter grids, reusable in testing.
- **costs.py** — commission + spread + slippage per unit of turnover. The #1 way
  retail backtests lie is by ignoring costs; this makes them real.
- **risk.py** — volatility targeting and a drawdown circuit-breaker. This is the
  RenTech pillar you *can* copy: ruthless risk control.
- **validation.py** — `walk_forward()`: picks parameters on a train window, then
  measures performance only on the *following* out-of-sample window, stitched
  into one honest equity curve. Reports in-sample vs out-of-sample Sharpe so you
  can see overfitting directly.

Rule of thumb from the output: if `out_of_sample` Sharpe collapses vs
`in_sample`, the edge was curve-fit. If it's below `buy_and_hold_oos`, it isn't
worth trading. Costs and risk controls are already applied to both.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...
python agent.py
```

## Extending it

- **Better data**: replace yfinance internals with Polygon / FMP / Alpha Vantage.
  Function signatures stay the same, so nothing else changes.
- **More tools**: add a function, register it in `TOOLS` in `agent.py`. The schema
  is generated automatically from the signature.
- **Deliverables**: add a tool that writes analysis to .xlsx or .docx.
- **Cheaper routine calls**: use a smaller model for tool-heavy loops and Opus
  only for the final synthesis.

## Important limits (read before going live)

- This is **research and education tooling**, not personalized investment advice.
- `backtest.py` does **not** place real orders. Live execution, position sizing,
  slippage, and broker integration are yours to build — and backtested returns
  routinely fail to survive real trading (overfitting, look-ahead bias, costs).
- Validate every number before acting on it. Free data has gaps and errors.
