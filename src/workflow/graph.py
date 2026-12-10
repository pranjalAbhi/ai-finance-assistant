
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from src.workflow.state import FinanceState
from src.workflow.nodes import (
    router_node,
    agent_worker_node,
    synthesizer_node,
)


def dispatch_agents(state: FinanceState):
    if state.get("route_action") != "execute":
        return "synthesizer"

    selected_agents = state.get("selected_agents", [])

    if not selected_agents:
        return "synthesizer"

    selected_agents = list(dict.fromkeys(selected_agents))

    return [
        Send(
            "agent_worker",
            {
                "user_query": state["user_query"],
                "agent_name": agent_name,
                "route_order": index,
                "user_context": state.get("user_context", {}),
            },
        )
        for index, agent_name in enumerate(selected_agents)
    ]


def build_graph():
    builder = StateGraph(FinanceState)

    builder.add_node("router", router_node)
    builder.add_node("agent_worker", agent_worker_node)
    builder.add_node("synthesizer", synthesizer_node)

    builder.add_edge(START, "router")

    builder.add_conditional_edges(
        "router",
        dispatch_agents,
    )

    builder.add_edge("agent_worker", "synthesizer")
    builder.add_edge("synthesizer", END)

    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()

    result = graph.invoke({
        "user_query": "What is an ETF?",
        "agent_results": [],
    })

    print("\nFinal response:")
    print(result["final_response"])

    print("\nResponse status:", result["response_status"])

    print("\nRetrieved sources:")
    for source in result["final_sources"]:
        print(source)
