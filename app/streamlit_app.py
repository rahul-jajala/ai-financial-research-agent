"""Streamlit UI for the agentic financial research assistant."""

import sys
from dataclasses import asdict
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from financial_agent.runner import research_stock_generator  # noqa: E402
from financial_agent.tracking.session_tracker import SessionTracker  # noqa: E402
from financial_agent.utils import normalize_ticker  # noqa: E402

st.set_page_config(
    page_title="Financial Research Agent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .react-step { padding: 0.75rem; border-radius: 0.5rem; margin-bottom: 0.5rem; }
    .step-tool-call { background: #1e3a5f; border-left: 4px solid #3b82f6; }
    .step-tool-result { background: #1a3d2e; border-left: 4px solid #22c55e; }
    .step-brief { background: #3d2e1a; border-left: 4px solid #f59e0b; }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_step(step) -> None:
    """Render a single ReAct step in the tracking panel."""
    if step.step_type == "tool_call":
        st.markdown(
            f'<div class="react-step step-tool-call">'
            f"<strong>Step {step.step_number}</strong> — Tool Call: "
            f"<code>{step.tool_name}</code><br/>Args: {step.tool_args}</div>",
            unsafe_allow_html=True,
        )
    elif step.step_type == "tool_result":
        st.markdown(
            f'<div class="react-step step-tool-result">'
            f"<strong>Step {step.step_number}</strong> — Observation: "
            f"<code>{step.tool_name}</code><br/>"
            f"<small>{step.content_preview}...</small></div>",
            unsafe_allow_html=True,
        )
        with st.expander(f"Full result: {step.tool_name}"):
            st.code(step.full_content or "", language="json")
    elif step.step_type == "final_brief":
        st.markdown(
            f'<div class="react-step step-brief">'
            f"<strong>Step {step.step_number}</strong> — Final Investment Brief</div>",
            unsafe_allow_html=True,
        )


def sidebar_history():
    """Show past research sessions in the sidebar."""
    st.sidebar.header("Session History")
    tracker = SessionTracker(storage_dir=ROOT / "data" / "sessions")
    sessions = tracker.list_sessions(limit=15)
    if not sessions:
        st.sidebar.info("No past sessions yet.")
        return
    for session in sessions:
        status_icon = "✅" if session.status == "completed" else "❌" if session.status == "failed" else "⏳"
        label = f"{status_icon} {session.ticker} ({session.session_id})"
        with st.sidebar.expander(label):
            st.caption(f"Started: {session.started_at}")
            if session.completed_at:
                st.caption(f"Completed: {session.completed_at}")
            st.caption(f"Steps: {len(session.steps)}")
            if session.investment_brief:
                st.markdown(session.investment_brief[:500] + "...")


def main():
    st.title("📈 Agentic Financial Research Assistant")
    st.caption(
        "Powered by LangGraph ReAct loop · LangChain · MCP · "
        "Fundamentals · News · Technicals · Analyst Ratings"
    )

    sidebar_history()

    col_input, col_info = st.columns([2, 1])
    with col_input:
        ticker_input = st.text_input(
            "Stock Ticker",
            value="RELIANCE.NS",
            placeholder="e.g. AAPL, MSFT, RELIANCE.NS, HDFCBANK.NS",
            help="US tickers (AAPL) or NSE tickers (RELIANCE.NS). Case insensitive.",
        )
    with col_info:
        if ticker_input:
            st.info(f"Normalized: **{normalize_ticker(ticker_input)}**")

    api_ok = bool(st.secrets.get("OPENAI_API_KEY") if hasattr(st, "secrets") else None)
    import os
    if not api_ok:
        api_ok = bool(os.getenv("OPENAI_API_KEY"))
    if not api_ok:
        st.warning("Set OPENAI_API_KEY in `.env` to run research.")
    if not os.getenv("TAVILY_API_KEY"):
        st.warning("Set TAVILY_API_KEY in `.env` for news sentiment.")

    run_btn = st.button("🔍 Run Research", type="primary", disabled=not api_ok)

    if "steps" not in st.session_state:
        st.session_state.steps = []
    if "brief" not in st.session_state:
        st.session_state.brief = ""
    if "running" not in st.session_state:
        st.session_state.running = False

    if run_btn and ticker_input:
        st.session_state.steps = []
        st.session_state.brief = ""
        st.session_state.running = True

        tracker = SessionTracker(storage_dir=ROOT / "data" / "sessions")
        track_col, brief_col = st.columns([1, 1])

        with track_col:
            st.subheader("ReAct Loop Tracker")
            steps_container = st.container()
        with brief_col:
            st.subheader("Investment Brief")
            brief_container = st.empty()
            brief_placeholder = brief_container.empty()

        progress = st.progress(0, text="Starting agent...")

        try:
            step_count = 0
            for event in research_stock_generator(ticker_input, tracker=tracker):
                if event["type"] == "step":
                    step = event["step"]
                    st.session_state.steps.append(asdict(step))
                    step_count += 1
                    with steps_container:
                        render_step(step)
                    progress.progress(
                        min(step_count * 15, 90),
                        text=f"Step {step_count}: {step.step_type}",
                    )
                elif event["type"] == "brief":
                    st.session_state.brief = event["content"]
                    brief_placeholder.markdown(event["content"])
                elif event["type"] == "complete":
                    progress.progress(100, text="Research complete!")
                    st.success(f"Session saved: {event['session'].session_id}")
                elif event["type"] == "error":
                    st.error(event["error"])
        except Exception as e:
            st.error(f"Research failed: {e}")
        finally:
            st.session_state.running = False

    elif st.session_state.steps:
        track_col, brief_col = st.columns([1, 1])
        with track_col:
            st.subheader("ReAct Loop Tracker")
            for step_data in st.session_state.steps:
                from financial_agent.tracking.session_tracker import ReActStep
                render_step(ReActStep(**step_data))
        with brief_col:
            st.subheader("Investment Brief")
            if st.session_state.brief:
                st.markdown(st.session_state.brief)

    with st.expander("Architecture"):
        st.markdown(
            """
            ```
            User Query → Agent Node (LLM) → Tool Node → Agent Node → ... → Brief
                              ↑___________________|
                              ReAct: Reason → Act → Observe
            ```

            **Tools:** `get_stock_financials` · `get_news_sentiment` ·
            `get_technical_indicators` · `get_analyst_ratings`

            **MCP Server:** `python -m financial_mcp.server` exposes the same tools to MCP clients.
            """
        )


if __name__ == "__main__":
    main()
