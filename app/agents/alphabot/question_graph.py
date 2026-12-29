"""문항 하나에 답하는 그래프. 초안(IAPI-004)과 보완 질문(IAPI-005)이 함께 쓴다.

START -> prepare_question -> answer_question <-> find_evidence
                             answer_question -> validate_answer -> END

검색은 최대 MAX_SEARCHES회. 다 쓰면 answer_question은 무조건 답한다.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.alphabot.context import AlphaContext
from app.agents.alphabot.question_nodes import (
    answer_question,
    find_evidence,
    prepare_question,
    validate_answer,
)
from app.agents.alphabot.state import QuestionState


def route_after_answer_question(state: QuestionState) -> str:
    """검색을 요청했으면 근거를 찾고, 아니면 답을 검증한다."""
    return "find_evidence" if state["messages"][-1].tool_calls else "validate_answer"


def build_question_graph() -> CompiledStateGraph:
    graph = StateGraph(QuestionState, context_schema=AlphaContext)

    graph.add_node("prepare_question", prepare_question)
    graph.add_node("answer_question", answer_question)
    graph.add_node("find_evidence", find_evidence)
    graph.add_node("validate_answer", validate_answer)

    graph.add_edge(START, "prepare_question")
    graph.add_edge("prepare_question", "answer_question")
    graph.add_conditional_edges(
        "answer_question",
        route_after_answer_question,
        ["find_evidence", "validate_answer"],
    )
    graph.add_edge("find_evidence", "answer_question")
    graph.add_edge("validate_answer", END)

    return graph.compile()


question_graph = build_question_graph()
