
from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


AgentName = Literal[
    "finance_qa",
    "portfolio_analysis",
    "market_analysis",
    "goal_planning",
    "news_synthesizer",
    "tax_education",
]

RouteAction = Literal[
    "execute",
    "clarify",
    "out_of_scope",
]

AgentStatus = Literal[
    "success",
    "partial",
    "error",
]

ResponseStatus = Literal[
    "success",
    "partial",
    "clarification",
    "out_of_scope",
    "error",
]


class SourceReference(TypedDict, total=False):
    source_id: str
    title: str
    uri: str
    source_type: str
    relevance_score: float
    retrieved_at: str


class AgentResult(TypedDict):
    agent_name: AgentName
    route_order: int
    status: AgentStatus
    content: str
    structured_data: dict[str, Any]
    sources: list[SourceReference]
    error: str | None


class FinanceState(TypedDict, total=False):
    # Request and conversation context
    request_id: str
    conversation_id: str
    user_query: str
    messages: Annotated[list[AnyMessage], add_messages]

    # User-provided financial context
    user_context: dict[str, Any]

    # Router output
    route_action: RouteAction
    selected_agents: list[AgentName]
    clarification_question: str

    # Per-worker execution context.
    # Used by dynamically dispatched agent nodes.
    agent_name: AgentName
    route_order: int

    # Results from parallel agents.
    # The reducer combines updates instead of overwriting them.
    agent_results: Annotated[list[AgentResult], add]

    # Final response
    final_response: str
    final_sources: list[SourceReference]
    response_status: ResponseStatus

    # Temporary compatibility fields.
    # Remove after graph.py and nodes.py are migrated.
    selected_agent: str
    agent_result: str
