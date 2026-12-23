"""
알파봇 초안 실행의 전체 상태와 문항별 상태.
그래프에 넣을 데이터의 모양과 초기값을 정한다.
"""

import operator
from typing import Annotated, Literal, NotRequired, TypedDict, Any, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Task(TypedDict):
    """초안 문항 또는 보완 질문 항목 하나의 입력."""

    task_id: str        # 이번 처리 작업의 ID. 현재 초안 작성에서는 question_id와 같은 값
    question_id: str    # 인수인계서 양식의 문항 ID. 결과를 원래 문항에 연결할 때 사용
    section: str | None # 문항이 속한 섹션 이름. 없으면 None
    name: str           # 문항 이름. 예: "정기 회의 시간"
    required: bool      # 양식에서 필수 문항인지 여부
    # 채움: 초안 답변 작성(fill)
    # 채움또는질문: 근거가 있으면 채우고, 없으면 작성자에게 질문(ask or fill or 생략(충돌시))
    # 질문만: 기존 내용에 대해 작성자에게 질문(ask)
    mode: Literal["채움", "채움또는질문", "질문만"]
    existing_content: str | None # 문항에 이미 적힌 내용. 초안 작성에서는 None, 보완 질문에서는 기존 내용을 전달할 수 있음
    rejection_reason: NotRequired[str | None]  # 보완 질문의 반려 사유. 질문만 항목에서 사용


class EvidenceRef(TypedDict):
    """모델에 공개한 E번호와 실제 근거 조각의 연결.(형태)"""

    kind: str
    id: str
    date: str | None


class DraftAnswer(TypedDict):
    """출처 검사까지 마친 문항 하나의 IAPI-004 결과."""

    questionId: str
    content: str | None
    sourceChunkIds: list[str]


class AgentState(TypedDict):
    """
    문항 하나의 LLM·검색 루프 동안 유지하는 상태.
    문항정보(task) + 근거 정보(refs) 메시지와 검색 횟수까지 담는 문항 하나의 실행 상태 전체
    """

    task: Task
    messages: Annotated[list[AnyMessage], add_messages]
    refs: dict[str, EvidenceRef]
    tool_count: int
    result: NotRequired[DraftAnswer]
    # 출처 검사 전 모델의 최종 답변(validators.AgentAnswer)
    # 보완 질문에서 충돌, 확인된 내용을 판단할 때 쓴다. 순환 import를 피하려고 Any로 둔다
    output: NotRequired[Any]


class DraftRunState(TypedDict):
    """Parent Graph에서 문항별 결과를 모으는 상태."""

    tasks: list[Task]
    results: Annotated[list[DraftAnswer], operator.add]
    answers: NotRequired[list[DraftAnswer]]


def initial_agent_state(task: Task) -> AgentState:
    """문항마다 별도 메시지와 근거 저장소를 만든다."""

    return {"task": task, "messages": [], "refs": {}, "tool_count": 0}


def initial_draft_run_state(tasks: list[Task]) -> DraftRunState:
    """각 실행의 누적 결과를 빈 목록으로 시작한다."""

    return {"tasks": list(tasks), "results": []}

# 보완질문 때 사용할 것들

class FilledItem(TypedDict):
    """반려 때 이미 글이 있는 작업본 항목."""

    work_item_id: str
    question_id: str
    name: str
    content: str


class FollowupResult(TypedDict):
    """IAPI-005 llm이 답변한 항목 하나의 결과. fill이면 content, sourceChunkIds, ask면 question."""

    workItemId: str
    action: Literal["fill", "ask"]
    content: NotRequired[str]
    sourceChunkIds: NotRequired[list[str]]
    question: NotRequired[str]


class FollowupRunState(TypedDict):
    """보완 질문 Parent Graph의 상태."""

    tasks: list[Task]  # 빈 항목 Task로 시작하고, 반려면 관련 작성 항목 Task가 더해진다
    rejection_reason: str | None
    filled_items: list[FilledItem]
    results: Annotated[list[FollowupResult], operator.add]
    omitted: Annotated[list[str], operator.add]  # 충돌로 결과를 생략한 workItemId
    output: NotRequired[list[FollowupResult]]


def initial_followup_run_state(
    tasks: list[Task], rejection_reason: str | None, filled_items: list[FilledItem]
) -> FollowupRunState:
    """빈 항목 Task와 반려 정보로 보완 질문 실행을 시작한다."""

    return {
        "tasks": list(tasks),
        "rejection_reason": rejection_reason,
        "filled_items": list(filled_items),
        "results": [],
        "omitted": [],
    }
