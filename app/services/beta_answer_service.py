"""베타봇 답 만들기 (IAPI-007). 요청 -> 그래프 실행 -> 응답

클라이언트 조립은 app/api/dependencies.py
"""

import asyncio

from app.agents.betabot.graph import BetaDeps, build_beta_graph
from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.beta_answer import BetaAnswerRequest, BetaAnswerResponse


def conversation_id_of(request: BetaAnswerRequest, call: InternalCall) -> str:
    # TODO X-Run-Scope의 실행 ID를 쓴다 (형식이 정해지면). 지금은 추적 번호로 대신한다
    return f"run-beta-{request.scope.handover_id}-{call.trace_id}"


# 베타봇 답 만들기
async def answer_beta_question(
    request: BetaAnswerRequest, call: InternalCall, deps: BetaDeps | None
) -> BetaAnswerResponse:
    # 1. 설정 확인. 키가 없으면 503
    if deps is None:
        raise AiServerError(
            ErrorCode.AI_PROVIDER_UNCONFIGURED,
            detail="OPENAI_API_KEY 또는 AI_SERVICE_TOKEN 없음",
        )
    s = get_settings()
    max_turns = s.beta_history_max_turns
    conversation_id = conversation_id_of(request, call)

    # 2. 그래프 실행. 전체 9초 넘으면 504
    graph = build_beta_graph(deps, run_scope=call.run_scope)
    try:
        async with asyncio.timeout(s.beta_timeout_seconds):
            final = await graph.ainvoke(
                {
                    "company_id": request.scope.company_id,
                    "handover_id": request.scope.handover_id,
                    "conversation_id": conversation_id,
                    "trace_id": call.trace_id,
                    "question": request.question,
                    "history": request.history[-max_turns:] if max_turns > 0 else [],
                    "rounds": [],
                    "ai_calls": [],
                    "tool_calls": [],
                }
            )
    except TimeoutError as e:
        raise AiServerError(ErrorCode.AI_TIMEOUT) from e

    # 3. 응답 변환
    return BetaAnswerResponse(
        conversation_id=conversation_id,
        verdict=final["verdict"],
        answer=final.get("answer"),
        evidence=final.get("evidence", []),
        conflicts=final.get("conflicts", []),
        ai_calls=final["ai_calls"],
        tool_calls=final["tool_calls"],
    )
