"""알파봇 그래프 state. 문항 하나, 초안 전체, 보완 질문 전체로 나뉜다."""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.agents.alphabot.models import (
    DraftAnswer,
    FollowupResult,
    ShownEvidence,
    Task,
    WrittenItem,
)
from app.agents.alphabot.outputs import AnswerOutput
from app.schemas.common import AiCall, ToolCall


class QuestionState(TypedDict, total=False):
    """문항 하나. 다른 문항과 메시지나 근거를 나누지 않는다."""

    task: Task
    messages: Annotated[list[AnyMessage], add_messages]
    refs: dict[str, ShownEvidence]  # 모델에 보여 준 번호(E1)와 실제 근거
    search_count: int

    output: AnswerOutput  # 모델이 낸 답 (출처 검사 전)
    result: DraftAnswer  # 출처 검사를 마친 답

    # 기록 (노드마다 덧붙임)
    ai_calls: Annotated[list[AiCall], operator.add]
    tool_calls: Annotated[list[ToolCall], operator.add]


class TaskWork(TypedDict):
    """문항마다 따로 실행하는 노드가 받는 값."""

    task: Task


class DraftState(TypedDict, total=False):
    tasks: list[Task]
    results: Annotated[list[DraftAnswer], operator.add]  # 끝난 순서대로 덧붙음
    answers: list[DraftAnswer]  # 요청한 문항 순서

    ai_calls: Annotated[list[AiCall], operator.add]
    tool_calls: Annotated[list[ToolCall], operator.add]


class FollowupState(TypedDict, total=False):
    # 빈 항목으로 시작하고, 반려면 관련된 작성 항목이 더해진다
    tasks: list[Task]
    rejection_reason: str | None
    written_items: list[WrittenItem]

    results: Annotated[list[FollowupResult], operator.add]  # 끝난 순서대로 덧붙음
    omitted_ids: Annotated[list[str], operator.add]  # 근거가 충돌해 결과를 뺀 항목
    ordered_results: list[FollowupResult]  # 요청한 항목 순서

    ai_calls: Annotated[list[AiCall], operator.add]
    tool_calls: Annotated[list[ToolCall], operator.add]


def create_question_state(task: Task) -> QuestionState:
    return {
        "task": task,
        "messages": [],
        "refs": {},
        "search_count": 0,
        "ai_calls": [],
        "tool_calls": [],
    }


def create_draft_state(tasks: list[Task]) -> DraftState:
    return {"tasks": tasks, "results": [], "ai_calls": [], "tool_calls": []}


def create_followup_state(
    tasks: list[Task], rejection_reason: str | None, written_items: list[WrittenItem]
) -> FollowupState:
    return {
        "tasks": tasks,
        "rejection_reason": rejection_reason,
        "written_items": written_items,
        "results": [],
        "omitted_ids": [],
        "ai_calls": [],
        "tool_calls": [],
    }
