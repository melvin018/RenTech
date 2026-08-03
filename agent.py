"""
agent.py — the analyst "brain": a Claude tool-use loop.

The model receives the user's question, decides which tools to call,
you execute them locally, feed results back, and it produces the analysis.

Run:  export ANTHROPIC_API_KEY=sk-...   then   python agent.py
"""
from __future__ import annotations
import json
import anthropic

from tools import market_data, valuation, filings, portfolio, backtest, validation

client = anthropic.Anthropic()
MODEL = "claude-opus-4-8"  # swap for a cheaper model for routine calls

SYSTEM = """You are a financial analyst agent. You fetch real data with your
tools before making any claim — never rely on memory for prices or fundamentals.
When you compute valuations or backtests, state your assumptions and their
sensitivity. You provide analysis and education, NOT personalized investment
advice or recommendations to buy/sell for a specific person. Flag uncertainty
and cite which tool/filing each number came from."""

# ---- tool registry: name -> (callable, json schema) -----------------------
TOOLS = {
    "get_quote":        (market_data.get_quote,        {"ticker": "string"}),
    "get_financials":   (market_data.get_financials,   {"ticker": "string"}),
    "get_price_history":(market_data.get_price_history, {"ticker": "string", "period": "string"}),
    "key_ratios":       (lambda ticker: valuation.key_ratios(market_data.get_financials(ticker)),
                                                       {"ticker": "string"}),
    "dcf":              (valuation.dcf,                {"fcf": "number", "growth": "number",
                                                        "discount": "number",
                                                        "shares_outstanding": "number"}),
    "comps":            (valuation.comps,              {"tickers": "array"}),
    "list_filings":     (filings.list_filings,         {"ticker": "string", "form": "string"}),
    "fetch_filing_text":(filings.fetch_filing_text,    {"url": "string"}),
    "asset_stats":      (portfolio.asset_stats,        {"tickers": "array"}),
    "portfolio_risk":   (portfolio.portfolio_risk,     {"tickers": "array", "weights": "array"}),
    "sma_crossover":    (backtest.sma_crossover,       {"ticker": "string", "fast": "number", "slow": "number"}),
    "rsi_reversion":    (backtest.rsi_reversion,       {"ticker": "string", "window": "number"}),
    "walk_forward":     (validation.walk_forward,      {"ticker": "string", "strategy": "string"}),
}


def _schema(name: str) -> dict:
    _, props = TOOLS[name]
    def typ(t): return {"array": {"type": "array", "items": {"type": "string"}}}.get(t, {"type": t})
    return {
        "name": name,
        "description": (TOOLS[name][0].__doc__ or name).strip().split("\n")[0],
        "input_schema": {"type": "object",
                         "properties": {k: typ(v) for k, v in props.items()},
                         "required": [next(iter(props))] if props else []},
    }


def run(user_message: str, max_turns: int = 8) -> str:
    tools = [_schema(n) for n in TOOLS]
    messages = [{"role": "user", "content": user_message}]

    for _ in range(max_turns):
        resp = client.messages.create(
            model=MODEL, max_tokens=2048, system=SYSTEM,
            tools=tools, messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")

        results = []
        for block in resp.content:
            if block.type == "tool_use":
                fn = TOOLS[block.name][0]
                try:
                    out = fn(**block.input)
                except Exception as e:                       # surface errors to the model
                    out = {"error": str(e)}
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(out, default=str)[:8000]})
        messages.append({"role": "user", "content": results})

    return "Stopped: hit max turns without a final answer."


if __name__ == "__main__":
    print(run("Analyze AAPL: pull the quote and key ratios, then give me a "
              "short bull vs bear summary. Note this is not investment advice."))
