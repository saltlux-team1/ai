"""보완 질문 만들기 (IAPI-005). Spring -> AI 서버."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.agents.alphabot.context import AlphaDeps
from app.api.dependencies import get_alpha_deps
from app.core.security import InternalCall, require_backend_call
from app.schemas.followups import FollowupRequest, FollowupResponse
from app.services.followup_service import plan_followups

router = APIRouter(tags=["알파봇"])


@router.post(
    "/followups",
    response_model=FollowupResponse,
    operation_id="planFollowups",
    summary="보완 질문 만들기 (IAPI-005)",
)
async def plan_handover_followups(
    body: FollowupRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    deps: Annotated[AlphaDeps | None, Depends(get_alpha_deps)],
) -> FollowupResponse:
    return await plan_followups(body, call, deps)
