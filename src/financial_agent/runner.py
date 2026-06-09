"""Research runner with streaming and session tracking."""

from collections.abc import Callable, Generator
from typing import Any

from langchain_core.messages import HumanMessage

from financial_agent.graph import build_graph
from financial_agent.tracking.session_tracker import ReActStep, SessionTracker
from financial_agent.utils import normalize_ticker


def _process_stream_event(
    messages: list,
    tracker: SessionTracker,
    on_step: Callable[[ReActStep], None] | None,
) -> str:
    """Process the latest message from a stream event; return brief if found."""
    if not messages:
        return ""
    last_msg = messages[-1]
    msg_type = type(last_msg).__name__

    if msg_type == "AIMessage":
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            for tc in last_msg.tool_calls:
                step = tracker.record_tool_call(tc["name"], tc.get("args", {}))
                if on_step:
                    on_step(step)
        elif last_msg.content:
            step = tracker.record_final_brief(last_msg.content)
            if on_step:
                on_step(step)
            return last_msg.content
    elif msg_type == "ToolMessage":
        step = tracker.record_tool_result(
            getattr(last_msg, "name", "unknown"),
            last_msg.content,
        )
        if on_step:
            on_step(step)
    return ""


def research_stock(
    ticker: str,
    stream: bool = True,
    on_step: Callable[[ReActStep], None] | None = None,
    tracker: SessionTracker | None = None,
) -> str:
    """Run the financial research agent on a given ticker.

    Args:
        ticker: Stock symbol (e.g. AAPL, RELIANCE.NS, reliance.ns)
        stream: Stream graph events for real-time tracking
        on_step: Callback invoked for each ReAct step
        tracker: Optional session tracker (creates one if not provided)

    Returns:
        Final investment brief as a string
    """
    normalized = normalize_ticker(ticker)
    graph = build_graph()
    tracker = tracker or SessionTracker()
    tracker.start_session(normalized)

    initial_state = {
        "messages": [
            HumanMessage(
                content=(
                    f"Please research {normalized} and produce a comprehensive "
                    "investment brief using all available research tools."
                )
            )
        ],
        "ticker": normalized,
        "financials": {},
        "news_sentiment": {},
        "technical_indicators": {},
        "analyst_ratings": {},
        "investment_brief": "",
    }

    final_brief = ""
    try:
        if stream:
            for event in graph.stream(initial_state, stream_mode="values"):
                messages = event.get("messages", [])
                brief = _process_stream_event(messages, tracker, on_step)
                if brief:
                    final_brief = brief
        else:
            result = graph.invoke(initial_state)
            messages = result.get("messages", [])
            brief = _process_stream_event(messages, tracker, on_step)
            if brief:
                final_brief = brief
            elif messages:
                final_brief = messages[-1].content
                tracker.record_final_brief(final_brief)
        tracker.complete_session()
    except Exception as e:
        tracker.fail_session(str(e))
        raise

    return final_brief


def research_stock_generator(
    ticker: str,
    tracker: SessionTracker | None = None,
) -> Generator[dict[str, Any], None, str]:
    """Generator yielding ReAct steps; returns final brief on completion."""
    normalized = normalize_ticker(ticker)
    graph = build_graph()
    tracker = tracker or SessionTracker()
    tracker.start_session(normalized)
    final_brief = ""

    initial_state = {
        "messages": [
            HumanMessage(
                content=(
                    f"Please research {normalized} and produce a comprehensive "
                    "investment brief using all available research tools."
                )
            )
        ],
        "ticker": normalized,
        "financials": {},
        "news_sentiment": {},
        "technical_indicators": {},
        "analyst_ratings": {},
        "investment_brief": "",
    }

    try:
        for event in graph.stream(initial_state, stream_mode="values"):
            messages = event.get("messages", [])
            if not messages:
                continue
            last_msg = messages[-1]
            msg_type = type(last_msg).__name__

            if msg_type == "AIMessage" and hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    step = tracker.record_tool_call(tc["name"], tc.get("args", {}))
                    yield {"type": "step", "step": step, "session": tracker.session}
            elif msg_type == "ToolMessage":
                step = tracker.record_tool_result(
                    getattr(last_msg, "name", "unknown"),
                    last_msg.content,
                )
                yield {"type": "step", "step": step, "session": tracker.session}
            elif msg_type == "AIMessage" and last_msg.content:
                step = tracker.record_final_brief(last_msg.content)
                final_brief = last_msg.content
                yield {"type": "brief", "step": step, "content": final_brief, "session": tracker.session}

        tracker.complete_session()
        yield {"type": "complete", "brief": final_brief, "session": tracker.session}
    except Exception as e:
        tracker.fail_session(str(e))
        yield {"type": "error", "error": str(e), "session": tracker.session}
        raise

    return final_brief
