"""
IAPI-005 보완 질문 만들기. 지금은 FAKE_AI 모드(가짜 모델/가짜 근거)만 제공한다.
"""

import logging
from functools import lru_cache
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends

from app.agents.alphabot.fakes import FakeFollowupModel, NoEvidenceModel, no_evidence_search
from app.agents.alphabot.followup_graph import build_followup_graph
from app.agents.alphabot.question_agent import build_question_agent
from app.agents.alphabot.state import FilledItem, Task, initial_followup_run_state
from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall, require_backend_call
from app.schemas.followups import FollowupRequest, FollowupResponse

logger = logging.getLogger(__name__)

router = APIRouter()


def request_conflicts(request: FollowupRequest) -> list[dict]:
    """
    정상 Spring 요청에서는 나올 수 없는 모순을 찾는다(ADR-016).
    errors에는 칸 위치와 이유 코드만 넣고 입력값은 넣지 않는다.
    """

    errors: list[dict] = []
    if request.rejection_reason is None and request.filled_items:
        errors.append({"field": "filledItems", "reason": "rejection_reason_missing"})

    seen: set[str] = set()
    items = [("emptyItems", item.work_item_id) for item in request.empty_items] + [
        ("filledItems", item.work_item_id) for item in request.filled_items
    ]
    counts = {"emptyItems": 0, "filledItems": 0}
    for group, work_item_id in items:
        index = counts[group]
        counts[group] += 1
        if work_item_id in seen:
            errors.append({"field": f"{group}.{index}.workItemId", "reason": "duplicate"})
        seen.add(work_item_id)
    return errors


def followup_tasks(request: FollowupRequest) -> list[Task]:
    """빈 필수 항목을 채움또는질문 Task로 바꾼다. 관련 작성 항목 Task는 그래프가 더한다."""

    return [
        {
            "task_id": item.work_item_id,
            "question_id": item.question_id,
            "section": None,
            "name": item.name,
            "required": True,
            "mode": "채움또는질문",
            "existing_content": None,
        }
        for item in request.empty_items
    ]


def filled_items(request: FollowupRequest) -> list[FilledItem]:
    return [
        {
            "work_item_id": item.work_item_id,
            "question_id": item.question_id,
            "name": item.name,
            "content": item.content,
        }
        for item in request.filled_items
    ]


@lru_cache
def get_followup_graph():
    """실제 IAPI-012·LLM 연결 전에는 가짜 모드만 제공한다."""

    if not get_settings().fake_ai:
        raise AiServerError(
            ErrorCode.EVIDENCE_STORE_UNAVAILABLE,
            detail="IAPI-012 검색 클라이언트가 아직 연결되지 않았습니다",
        )
    agent = build_question_agent(NoEvidenceModel(), no_evidence_search)
    return build_followup_graph(agent, FakeFollowupModel())


def get_followup_graph_factory():
    """본문 검증이 끝나기 전에는 검색 연결 상태를 검사하지 않는다."""

    return get_followup_graph


@router.post("/followups", response_model=FollowupResponse)
def plan_followups(
    payload: FollowupRequest,
    caller: Annotated[InternalCall, Depends(require_backend_call)],
    graph_factory: Annotated[Any, Depends(get_followup_graph_factory)],
) -> FollowupResponse:
    """빈 필수 항목은 채움 또는 질문, 반려 관련 작성 항목은 질문을 만든다. 저장은 Spring이 맡는다."""

    errors = request_conflicts(payload)
    if errors:
        # Spring 쪽 버그. 내용 없이 모순 종류만 경고 로그로 남긴다(예외 핸들러가 기록)
        reasons = ", ".join(f"{e['field']}:{e['reason']}" for e in errors)
        raise AiServerError(
            ErrorCode.INVALID_REQUEST,
            detail=f"보완 질문 요청 모순 traceId={caller.trace_id} {reasons}",
            errors=errors,
        )

    conversation_id = f"run-followup-{payload.scope.handover_id}-{uuid4().hex}"
    graph = graph_factory()
    try:
        result = graph.invoke(
            initial_followup_run_state(
                followup_tasks(payload), payload.rejection_reason, filled_items(payload)
            ),
            config={"max_concurrency": 5},
        )
    except ValueError as exc:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail=str(exc)) from exc

    if result["omitted"]:
        logger.warning(
            "보완 질문 충돌로 결과 생략 traceId=%s workItemIds=%s",
            caller.trace_id,
            ",".join(result["omitted"]),
        )

    return FollowupResponse(
        conversation_id=conversation_id,
        results=result["output"],
        ai_calls=[],    # LLM 호출 기록 (실제 LLM 연결 때 채움)
        tool_calls=[],  # tool 호출 기록
    )
