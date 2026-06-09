"""MCP server that exposes financial research tools via Model Context Protocol.

Run with: python -m financial_mcp.server
Or configure in your MCP client (Cursor, Claude Desktop, etc.)
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from financial_agent.tools import (  # noqa: E402
    get_analyst_ratings,
    get_news_sentiment,
    get_stock_financials,
    get_technical_indicators,
)
from financial_agent.utils import normalize_ticker  # noqa: E402

mcp_server = FastMCP(
    "Financial Research Agent",
    instructions=(
        "Financial research tools for fundamental analysis, news sentiment, "
        "technical indicators, and analyst ratings. Use ticker symbols like "
        "AAPL (US) or RELIANCE.NS (NSE India)."
    ),
)


@mcp_server.tool()
def stock_financials(ticker: str) -> str:
    """Fetch key fundamental financial metrics (P/E, EPS, margins, debt, growth)."""
    return get_stock_financials.invoke({"ticker": normalize_ticker(ticker)})


@mcp_server.tool()
def news_sentiment(ticker: str) -> str:
    """Search recent news and compute bullish/bearish/neutral sentiment."""
    return get_news_sentiment.invoke({"ticker": normalize_ticker(ticker)})


@mcp_server.tool()
def technical_indicators(ticker: str) -> str:
    """Calculate RSI, MACD, SMAs, golden/death cross, and volume analysis."""
    return get_technical_indicators.invoke({"ticker": normalize_ticker(ticker)})


@mcp_server.tool()
def analyst_ratings(ticker: str) -> str:
    """Fetch analyst consensus ratings and price targets."""
    return get_analyst_ratings.invoke({"ticker": normalize_ticker(ticker)})


@mcp_server.tool()
def full_research_brief(ticker: str) -> str:
    """Run the full LangGraph ReAct agent and return a structured investment brief."""
    from financial_agent.runner import research_stock

    brief = research_stock(normalize_ticker(ticker), stream=False)
    return brief or json.dumps({"error": "No brief generated", "ticker": ticker})


def main():
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
