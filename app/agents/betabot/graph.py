"""베타봇 그래프 (IAPI-007). 근거 찾기를 도구로 쓰는 에이전트.

START -> prepare_query -> find_evidence <-> agent -> validate_output -> build_response -> END
업무 밖 질문이면 prepare_query -> build_response로 바로 끝난다.

근거 찾기는 최대 max_searches회 (첫 검색 포함). 다 쓰면 agent는 무조건 답한다.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.betabot.context import BetaContext
from app.agents.betabot.nodes import (
    agent,
    build_response,
    find_evidence,
    prepare_query,
    validate_output,
)
from app.agents.betabot.state import BetaState


def route_after_prepare_query(state: BetaState) -> str:
    """업무 질문이면 검색하고, 업무 밖이면 바로 끝낸다."""
    return "find_evidence" if state["in_scope"] else "build_response"


def route_after_agent(state: BetaState) -> str:
    """agent가 새 검색 문장을 남겼으면 다시 찾고, 아니면 답을 검증한다."""
    return "find_evidence" if state.get("pending_query") else "validate_output"


def build_beta_graph() -> CompiledStateGraph:
    """노드를 연결해 그래프를 만든다."""
    graph = StateGraph(BetaState, context_schema=BetaContext)

    graph.add_node("prepare_query", prepare_query)
    graph.add_node("find_evidence", find_evidence)
    graph.add_node("agent", agent)
    graph.add_node("validate_output", validate_output)
    graph.add_node("build_response", build_response)

    # find_evidence와 agent가 서로 오가며 반복한다. 횟수는 agent가 제한한다
    graph.add_edge(START, "prepare_query")
    graph.add_conditional_edges("prepare_query", route_after_prepare_query)
    graph.add_edge("find_evidence", "agent")
    graph.add_conditional_edges("agent", route_after_agent)
    graph.add_edge("validate_output", "build_response")
    graph.add_edge("build_response", END)

    return graph.compile()


# 요청마다 다른 값은 ainvoke의 context로 받으므로 한 번만 만들어 다시 쓴다
beta_graph = build_beta_graph()
