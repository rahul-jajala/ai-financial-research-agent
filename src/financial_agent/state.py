from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared working memory for the ReAct research session."""

    messages: Annotated[list[BaseMessage], add_messages]
    ticker: str
    financials: dict
    news_sentiment: dict
    technical_indicators: dict
    analyst_ratings: dict
    investment_brief: str
