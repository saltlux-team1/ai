"""보완 질문 그래프 (IAPI-005). 항목마다 채우거나 질문을 만들고 요청 순서로 모은다.

START -> select_related -> plan_item (항목마다) -> collect_results -> END
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from app.agents.alphabot.context import AlphaContext
from app.agents.alphabot.followup_nodes import (
    collect_results,
    plan_item,
    select_related,
)
from app.agents.alphabot.state import FollowupState


def route_after_select_related(state: FollowupState) -> list[Send] | str:
    """항목마다 plan_item을 따로 실행한다. 항목이 없으면 바로 끝낸다."""
    if not state["tasks"]:
        return "collect_results"

    return [Send("plan_item", {"task": task}) for task in state["tasks"]]


def build_followup_graph() -> CompiledStateGraph:
    graph = StateGraph(FollowupState, context_schema=AlphaContext)

    graph.add_node("select_related", select_related)
    graph.add_node("plan_item", plan_item)
    graph.add_node("collect_results", collect_results)

    graph.add_edge(START, "select_related")
    graph.add_conditional_edges(
        "select_related", route_after_select_related, ["plan_item", "collect_results"]
    )
    graph.add_edge("plan_item", "collect_results")
    graph.add_edge("collect_results", END)

    return graph.compile()


followup_graph = build_followup_graph()
