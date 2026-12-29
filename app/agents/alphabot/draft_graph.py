"""초안 그래프 (IAPI-004). 문항마다 답을 동시에 쓰고 요청 순서로 모은다.

START -> validate_tasks -> write_answer (문항마다) -> collect_answers -> END
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from app.agents.alphabot.context import AlphaContext
from app.agents.alphabot.draft_nodes import (
    collect_answers,
    validate_tasks,
    write_answer,
)
from app.agents.alphabot.state import DraftState


def route_after_validate_tasks(state: DraftState) -> list[Send] | str:
    """문항마다 write_answer를 따로 실행한다. 문항이 없으면 바로 끝낸다."""
    if not state["tasks"]:
        return "collect_answers"

    return [Send("write_answer", {"task": task}) for task in state["tasks"]]


def build_draft_graph() -> CompiledStateGraph:
    graph = StateGraph(DraftState, context_schema=AlphaContext)

    graph.add_node("validate_tasks", validate_tasks)
    graph.add_node("write_answer", write_answer)
    graph.add_node("collect_answers", collect_answers)

    graph.add_edge(START, "validate_tasks")
    graph.add_conditional_edges(
        "validate_tasks",
        route_after_validate_tasks,
        ["write_answer", "collect_answers"],
    )
    graph.add_edge("write_answer", "collect_answers")
    graph.add_edge("collect_answers", END)

    return graph.compile()


draft_graph = build_draft_graph()
