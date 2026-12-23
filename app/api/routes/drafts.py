"""
IAPI-004 초안 쓰기. FAKE_AI에서 IAPI_012_SMOKE를 켜면 Spring 검색을 호출한다.
"""

from functools import lru_cache
from typing import Annotated, Any


from fastapi import APIRouter, Depends

from app.agents.alphabot.draft_graph import build_draft_graph
from app.agents.alphabot.evidence_client import build_evidence_search
from app.agents.alphabot.fakes import NoEvidenceModel, no_evidence_search
from app.agents.alphabot.question_agent import build_question_agent
from app.agents.alphabot.state import Task, initial_draft_run_state
from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall, require_backend_call
from app.schemas.drafts import DraftRequest, DraftResponse
from app.agents.alphabot.live_model import create_live_model

router = APIRouter()


def draft_tasks(request: DraftRequest) -> list[Task]:
    """요청 문항을 순서대로 문항 에이전트에 전달할 초안용 Task로 바꾼다."""

    return [
        {
            "task_id": question.question_id,
            "question_id": question.question_id,
            "section": question.section,
            "name": question.name,
            "required": question.required,
            "mode": "채움",
            "existing_content": None,
        }
        for question in request.questions
    ]


@lru_cache
def get_draft_graph():
    """가짜 모델과 빈 근거를 사용하는 테스트 그래프를 만든다."""
    return build_draft_graph(build_question_agent(NoEvidenceModel(), no_evidence_search))

def get_draft_graph_factory():
    """본문 검증이 끝나기 전에는 검색 연결 상태를 검사하지 않는다."""

    return get_draft_graph


@router.post("/drafts", response_model=DraftResponse)
def write_draft(
    payload: DraftRequest,  # DraftRequest 검사를 통과한 요청
    caller: Annotated[InternalCall, Depends(require_backend_call)], # 스프링 내부 호출 인증 결과
    graph_factory: Annotated[Any, Depends(get_draft_graph_factory)],
) -> DraftResponse:
    """문항별 초안을 생성한다. 저장과 업무 재시도는 Spring이 맡는다."""

    conversation_id = f"run-draft-{payload.scope.handover_id}-{caller.trace_id}"
    settings = get_settings()
    if settings.fake_ai and not settings.iapi_012_smoke:
        graph = graph_factory()
    else:
        if not settings.fake_ai and settings.openai_api_key is None:
            raise AiServerError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED,
                detail="OPENAI_API_KEY 설정이 필요합니다",
            )

        search = build_evidence_search(
            settings,
            scope=payload.scope,
            caller=caller,
            conversation_id=conversation_id,
            # BM25는 검색어를 사용하지만, IAPI-012 요청에는 벡터 필드가 필요하다.
            query_vector=[1.0] + [0.0] * 3071,
        )
        model = NoEvidenceModel() if settings.fake_ai else create_live_model(settings)
        graph = build_draft_graph(build_question_agent(model, search))
    try:
        result = graph.invoke(
            initial_draft_run_state(draft_tasks(payload)),
            config={"max_concurrency": 5},
        )
    except ValueError as exc:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail=str(exc)) from exc

    # 응답 json의 모양과 값을 담음
    return DraftResponse(
        conversation_id=conversation_id,
        answers=result["answers"],  # 그래프가 만든 문항별 답변
        ai_calls=[],    # LLM 호출 기록 
        tool_calls=[],  # tool 호출 기록
    )
