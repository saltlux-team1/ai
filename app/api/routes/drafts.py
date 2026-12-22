"""
IAPI-004 초안 쓰기. FAKE_AI에서 IAPI_012_SMOKE를 켜면 Spring 검색을 호출한다.
"""

from functools import lru_cache
from typing import Annotated, Any
from uuid import uuid4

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
    """
    실행할 그래프(ParentGraph)를 만든다.
    실제 IAPI-012 연결 전에는 가짜 근거 모드만 제공한다.
    """

    if not get_settings().fake_ai:
        raise AiServerError(
            ErrorCode.EVIDENCE_STORE_UNAVAILABLE,
            detail="IAPI-012 검색 클라이언트가 아직 연결되지 않았습니다",
        )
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

    conversation_id = f"run-draft-{payload.scope.handover_id}-{uuid4().hex}"
    settings = get_settings()
    if settings.fake_ai and settings.iapi_012_smoke:
        search = build_evidence_search(
            settings,
            scope=payload.scope,
            caller=caller,
            conversation_id=conversation_id,
            query_vector=[1.0] + [0.0] * 3071,  # 임시) 임베딩 없이 HTTP 연결만 확인한다.
        )
        graph = build_draft_graph(build_question_agent(NoEvidenceModel(), search))
    else:
        graph = graph_factory() # 실행할 그래프를 가져온다.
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
