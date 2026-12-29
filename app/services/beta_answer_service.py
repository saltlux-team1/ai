"""베타봇 답 만들기 (IAPI-007). 요청 -> 그래프 실행 -> 응답.

클라이언트 조립은 app/api/dependencies.py에 있다.
"""

import asyncio

from app.agents.betabot.context import BetaContext, BetaDeps
from app.agents.betabot.graph import beta_graph
from app.agents.betabot.state import BetaState
from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.beta_answer import BetaAnswerRequest, BetaAnswerResponse, HistoryTurn


async def answer_beta_question(
    request: BetaAnswerRequest, call: InternalCall, deps: BetaDeps | None
) -> BetaAnswerResponse:
    """질문 하나에 답한다. 전체 시간을 넘기면 504로 끝낸다."""
    # 키가 없으면 503. 요청 검증(422)이 먼저 나가도록 여기서 확인한다
    if deps is None:
        raise AiServerError(
            ErrorCode.AI_PROVIDER_UNCONFIGURED,
            detail="OPENAI_API_KEY 또는 AI_SERVICE_TOKEN 없음",
        )

    settings = get_settings()
    state = _build_initial_state(
        request, call, max_history_turns=settings.beta_history_max_turns
    )
    # 토큰은 기록에 남지 않게 state가 아니라 context로 넘긴다
    context = BetaContext(deps=deps, run_scope=call.run_scope)

    try:
        async with asyncio.timeout(settings.beta_timeout_seconds):
            final = await beta_graph.ainvoke(state, context=context)
    except TimeoutError as e:
        raise AiServerError(ErrorCode.AI_TIMEOUT) from e

    return _to_response(final)


def _build_initial_state(
    request: BetaAnswerRequest, call: InternalCall, *, max_history_turns: int
) -> BetaState:
    """그래프에 넣을 첫 값. 목록 세 개는 노드가 뒤에 덧붙인다."""
    return {
        "company_id": request.scope.company_id,
        "handover_id": request.scope.handover_id,
        "conversation_id": _build_conversation_id(request, call),
        "trace_id": call.trace_id,
        "question": request.question,
        "history": _get_recent_history(request.history, max_history_turns),
        "rounds": [],
        "ai_calls": [],
        "tool_calls": [],
    }


def _build_conversation_id(request: BetaAnswerRequest, call: InternalCall) -> str:
    # Spring이 X-Run-Scope에 서명한 실행 ID와 같아야 한다. 다르면 IAPI-012가 거절한다
    return f"run-beta-{request.scope.handover_id}-{call.trace_id}"


def _get_recent_history(
    history: list[HistoryTurn], max_turns: int
) -> list[HistoryTurn]:
    """모델 입력이 길어지지 않게 최근 대화만 남긴다."""
    # [-0:]은 전체를 돌려주므로 0은 따로 처리한다
    if max_turns <= 0:
        return []

    return history[-max_turns:]


def _to_response(final: BetaState) -> BetaAnswerResponse:
    return BetaAnswerResponse(
        conversation_id=final["conversation_id"],
        verdict=final["verdict"],
        answer=final["answer"],
        evidence=final["evidence"],
        conflicts=final["conflicts"],
        ai_calls=final["ai_calls"],
        tool_calls=final["tool_calls"],
    )
