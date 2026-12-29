"""건의 LangSmith 기록 삭제 (IAPI-011). Spring JOB-09가 건을 닫은 뒤 부른다."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_trace_deleter
from app.core.security import InternalCall, require_backend_call
from app.schemas.trace_deletion import TraceDeletionRequest, TraceDeletionResponse
from app.services.trace_deletion_service import TraceDeleter

router = APIRouter(tags=["건 종료"])


@router.post(
    "/trace-deletions",
    operation_id="deleteHandoverTraces",
    summary="건의 AI 호출 전문과 LangSmith 기록 삭제",
    response_model=TraceDeletionResponse,
    response_model_by_alias=True,
)
async def delete_handover_traces(
    body: TraceDeletionRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    deleter: Annotated[TraceDeleter, Depends(get_trace_deleter)],
) -> TraceDeletionResponse:
    return await deleter.delete(body, call)
