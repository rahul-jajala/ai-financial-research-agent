from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from financial_agent.agent import SYSTEM_PROMPT, create_agent
from financial_agent.state import AgentState
from financial_agent.tools import TOOLS


def agent_node(state: AgentState) -> dict:
    """Core reasoning node — LLM decides to call tools or produce final brief."""
    llm_with_tools = create_agent()
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def build_graph():
    """Construct and compile the ReAct agent graph.

    Flow: START → agent → (tool call?) → tools → agent → ... → END
    """
    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", ToolNode(TOOLS))
    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges("agent", tools_condition)
    graph_builder.add_edge("tools", "agent")
    return graph_builder.compile()
