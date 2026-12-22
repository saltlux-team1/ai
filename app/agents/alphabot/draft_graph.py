"""
IAPI-004 초안의 문항 분배·결과 병합 그래프.
각 문항을 실행하고 결과를 모은다.
"""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents.alphabot.state import (
    DraftRunState,
    Task,
    initial_agent_state,
)


class QuestionWork(TypedDict):
    task: Task


def build_draft_graph(question_agent: Any):
    """같은 문항 그래프를 독립 상태로 실행한 뒤 원래 문항 순서로 모은다."""

    # 문항 ID 중복과 초안 작성(채움)인지 확인
    def prepare(state: DraftRunState) -> dict:
        ids = [task["question_id"] for task in state["tasks"]]
        if len(ids) != len(set(ids)):
            raise ValueError("초안 요청의 문항 ID가 중복되었습니다")
        if any(task["mode"] != "채움" for task in state["tasks"]):
            raise ValueError("초안에는 채움 문항만 전달할 수 있습니다")
        return {}

    # 다음에 어느 노드를 어떤 데이터로 실행할지 결정
    def dispatch(state: DraftRunState) -> list[Send] | str:

        if not state["tasks"]:
            return "aggregate"

        return [Send("question", {"task": task}) for task in state["tasks"]]

    # 문항 1개를 받아서 초기 상태를 만들고 question_agent 실행
    def run_question(work: QuestionWork) -> dict:

        result = question_agent.invoke(initial_agent_state(work["task"]))

        return {"results": [result["result"]]}

    # 모인 답변이 요청 문항과 일치하는지 확인 및 원래 요청 순서대로 정리
    def aggregate(state: DraftRunState) -> dict:

        expected = [task["question_id"] for task in state["tasks"]]
        answers = state["results"]
        found = [answer["questionId"] for answer in answers]

        if len(found) != len(expected) or len(set(found)) != len(found):
            raise ValueError("초안의 문항 결과 개수 또는 ID가 올바르지 않습니다")

        if set(found) != set(expected):
            raise ValueError("초안의 문항 결과가 요청 문항과 일치하지 않습니다")

        for answer in answers:
            content = answer["content"]
            sources = answer["sourceChunkIds"]

            if (content is None and sources) or (content is not None and not sources):
                raise ValueError("초안 내용과 출처가 일치하지 않습니다")

        by_id = {answer["questionId"]: answer for answer in answers}
        
        return {"answers": [by_id[question_id] for question_id in expected]}

    builder = StateGraph(DraftRunState)

    builder.add_node("prepare", prepare)
    builder.add_node("question", run_question)
    builder.add_node("aggregate", aggregate)

    builder.add_edge(START, "prepare")
    builder.add_conditional_edges("prepare", dispatch, ["question", "aggregate"])
    builder.add_edge("question", "aggregate")
    builder.add_edge("aggregate", END)

    return builder.compile()
