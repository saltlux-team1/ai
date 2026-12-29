"""AI 초안 쓰기 (IAPI-004). 요청 -> 그래프 실행 -> 응답.

클라이언트 조립은 app/api/dependencies.py에 있다. 저장과 업무 재시도는 Spring이 맡는다.
"""

import asyncio

from app.agents.alphabot.context import MAX_CONCURRENT_TASKS, AlphaContext, AlphaDeps
from app.agents.alphabot.draft_graph import draft_graph
from app.agents.alphabot.models import Task, TaskMode
from app.agents.alphabot.state import DraftState, create_draft_state
from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.drafts import DraftAnswerResponse, DraftRequest, DraftResponse


async def write_drafts(
    request: DraftRequest, call: InternalCall, deps: AlphaDeps | None
) -> DraftResponse:
    """문항마다 초안을 쓴다. 근거가 없는 문항은 비워 둔다."""
    # 키가 없으면 503. 요청 검증(422)이 먼저 나가도록 여기서 확인한다
    if deps is None:
        raise AiServerError(
            ErrorCode.AI_PROVIDER_UNCONFIGURED,
            detail="OPENAI_API_KEY 또는 AI_SERVICE_TOKEN 없음",
        )

    context = _build_context(request, call, deps)
    try:
        async with asyncio.timeout(get_settings().alpha_timeout_seconds):
            final = await draft_graph.ainvoke(
                create_draft_state(to_tasks(request)),
                config={"max_concurrency": MAX_CONCURRENT_TASKS},
                context=context,
            )
    except TimeoutError as e:
        raise AiServerError(ErrorCode.AI_TIMEOUT) from e
    except ValueError as e:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail=str(e)) from e

    return _to_response(context.conversation_id, final)


def _build_context(
    request: DraftRequest, call: InternalCall, deps: AlphaDeps
) -> AlphaContext:
    handover_id = request.scope.handover_id

    return AlphaContext(
        deps=deps,
        company_id=request.scope.company_id,
        handover_id=handover_id,
        # Spring이 X-Run-Scope에 서명한 실행 ID와 같아야 한다. 다르면 IAPI-012가 거절한다
        conversation_id=f"run-draft-{handover_id}-{call.trace_id}",
        trace_id=call.trace_id,
        purpose="draft",
        run_scope=call.run_scope,
    )


def to_tasks(request: DraftRequest) -> list[Task]:
    return [
        Task(
            task_id=question.question_id,
            question_id=question.question_id,
            section=question.section,
            name=question.name,
            mode=TaskMode.FILL,
        )
        for question in request.questions
    ]


def _to_response(conversation_id: str, final: DraftState) -> DraftResponse:
    return DraftResponse(
        conversation_id=conversation_id,
        answers=[
            DraftAnswerResponse(
                question_id=answer.question_id,
                content=answer.content,
                source_chunk_ids=answer.source_chunk_ids,
            )
            for answer in final["answers"]
        ],
        ai_calls=final["ai_calls"],
        tool_calls=final["tool_calls"],
    )
