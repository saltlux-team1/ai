"""AI 초안 쓰기 (IAPI-004). Spring -> AI 서버."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.agents.alphabot.context import AlphaDeps
from app.api.dependencies import get_alpha_deps
from app.core.security import InternalCall, require_backend_call
from app.schemas.drafts import DraftRequest, DraftResponse
from app.services.draft_service import write_drafts

router = APIRouter(tags=["알파봇"])


@router.post(
    "/drafts",
    response_model=DraftResponse,
    operation_id="writeDrafts",
    summary="AI 초안 쓰기 (IAPI-004)",
)
async def write_handover_drafts(
    body: DraftRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    deps: Annotated[AlphaDeps | None, Depends(get_alpha_deps)],
) -> DraftResponse:
    return await write_drafts(body, call, deps)
