"""Shared utilities for ticker normalization and JSON parsing."""


def normalize_ticker(ticker: str) -> str:
    """Normalize ticker input: strip whitespace and uppercase."""
    return ticker.strip().upper()


def parse_tool_result(content: str) -> dict:
    """Safely parse JSON tool output into a dict."""
    import json

    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return {}
