"""베타봇 답 만들기 (IAPI-007). Spring -> AI 서버."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.agents.betabot.context import BetaDeps
from app.api.dependencies import get_beta_deps
from app.core.security import InternalCall, require_backend_call
from app.schemas.beta_answer import BetaAnswerRequest, BetaAnswerResponse
from app.services.beta_answer_service import answer_beta_question

router = APIRouter(tags=["베타봇"])


@router.post(
    "/beta-answers",
    response_model=BetaAnswerResponse,
    operation_id="answerBetaQuestion",
    summary="베타봇 답 만들기 (IAPI-007)",
)
async def answer_beta(
    body: BetaAnswerRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    deps: Annotated[BetaDeps | None, Depends(get_beta_deps)],
) -> BetaAnswerResponse:
    return await answer_beta_question(body, call, deps)
