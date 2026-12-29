"""보완 질문 만들기 (IAPI-005). 요청 -> 그래프 실행 -> 응답.

클라이언트 조립은 app/api/dependencies.py에 있다. 저장과 업무 재시도는 Spring이 맡는다.
"""

import asyncio
import logging

from app.agents.alphabot.context import MAX_CONCURRENT_TASKS, AlphaContext, AlphaDeps
from app.agents.alphabot.followup_graph import followup_graph
from app.agents.alphabot.models import Task, TaskMode, WrittenItem
from app.agents.alphabot.state import FollowupState, create_followup_state
from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.followups import (
    FollowupRequest,
    FollowupResponse,
    FollowupResultResponse,
)

logger = logging.getLogger(__name__)


async def plan_followups(
    request: FollowupRequest, call: InternalCall, deps: AlphaDeps | None
) -> FollowupResponse:
    """빈 필수 항목은 채우거나 질문하고, 반려와 관련된 작성 항목은 질문한다."""
    # 요청이 잘못됐으면 키가 없어도 422를 먼저 돌려준다
    _validate_request(request, trace_id=call.trace_id)
    if deps is None:
        raise AiServerError(
            ErrorCode.AI_PROVIDER_UNCONFIGURED,
            detail="OPENAI_API_KEY 또는 AI_SERVICE_TOKEN 없음",
        )

    context = _build_context(request, call, deps)
    try:
        async with asyncio.timeout(get_settings().alpha_timeout_seconds):
            final = await followup_graph.ainvoke(
                _build_initial_state(request),
                config={"max_concurrency": MAX_CONCURRENT_TASKS},
                context=context,
            )
    except TimeoutError as e:
        raise AiServerError(ErrorCode.AI_TIMEOUT) from e
    except ValueError as e:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail=str(e)) from e

    if final["omitted_ids"]:
        logger.warning(
            "보완 질문 충돌로 결과 생략 traceId=%s workItemIds=%s",
            call.trace_id,
            ",".join(final["omitted_ids"]),
        )

    return _to_response(context.conversation_id, final)


def _validate_request(request: FollowupRequest, *, trace_id: str) -> None:
    """정상 Spring 요청에서는 나올 수 없는 모순을 찾는다(ADR-016)."""
    errors = _find_conflicts(request)
    if not errors:
        return

    # Spring 쪽 버그다. 입력값 없이 필드 위치와 이유만 예외 핸들러가 경고 로그로 남긴다
    reasons = ", ".join(f"{error['field']}:{error['reason']}" for error in errors)
    raise AiServerError(
        ErrorCode.INVALID_REQUEST,
        detail=f"보완 질문 요청 모순 traceId={trace_id} {reasons}",
        errors=errors,
    )


def _find_conflicts(request: FollowupRequest) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    if request.rejection_reason is None and request.filled_items:
        errors.append({"field": "filledItems", "reason": "rejection_reason_missing"})

    groups = [
        ("emptyItems", request.empty_items),
        ("filledItems", request.filled_items),
    ]
    seen_ids: set[str] = set()
    for group, items in groups:
        for index, item in enumerate(items):
            if item.work_item_id in seen_ids:
                field = f"{group}.{index}.workItemId"
                errors.append({"field": field, "reason": "duplicate"})
            seen_ids.add(item.work_item_id)

    return errors


def _build_context(
    request: FollowupRequest, call: InternalCall, deps: AlphaDeps
) -> AlphaContext:
    handover_id = request.scope.handover_id

    return AlphaContext(
        deps=deps,
        company_id=request.scope.company_id,
        handover_id=handover_id,
        # Spring이 X-Run-Scope에 서명한 실행 ID와 같아야 한다. 다르면 IAPI-012가 거절한다
        conversation_id=f"run-followup-{handover_id}-{call.trace_id}",
        trace_id=call.trace_id,
        purpose="followup",
        run_scope=call.run_scope,
    )


def _build_initial_state(request: FollowupRequest) -> FollowupState:
    """빈 항목만 처리할 일로 넣는다. 관련된 작성 항목은 그래프가 골라 더한다."""
    tasks = [
        Task(
            task_id=item.work_item_id,
            question_id=item.question_id,
            section=None,
            name=item.name,
            mode=TaskMode.FILL_OR_ASK,
        )
        for item in request.empty_items
    ]
    written_items = [
        WrittenItem(item.work_item_id, item.question_id, item.name, item.content)
        for item in request.filled_items
    ]

    return create_followup_state(tasks, request.rejection_reason, written_items)


def _to_response(conversation_id: str, final: FollowupState) -> FollowupResponse:
    return FollowupResponse(
        conversation_id=conversation_id,
        results=[
            FollowupResultResponse(
                work_item_id=result.work_item_id,
                action=result.action.value,
                content=result.content,
                source_chunk_ids=result.source_chunk_ids,
                question=result.question,
            )
            for result in final["ordered_results"]
        ],
        ai_calls=final["ai_calls"],
        tool_calls=final["tool_calls"],
    )
