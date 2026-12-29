"""IAPI-010 LangSmith 평가 기록. Spring JOB-10(처음)·JOB-11(다시 시도)이 실행마다 한 번 부른다."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_recorder
from app.core.security import InternalCall, require_backend_call
from app.schemas.eval_record import EvalRecordRequest, EvalRecordResponse
from app.services.eval_record_service import Recorder

router = APIRouter(tags=["평가"])


@router.post(
    "/eval-records",
    operation_id="recordEvalRun",
    summary="LangSmith 평가 기록",
    response_model=EvalRecordResponse,
    response_model_by_alias=True,
)
async def record_eval_run(
    body: EvalRecordRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    recorder: Annotated[Recorder, Depends(get_recorder)],
) -> EvalRecordResponse:
    return await recorder.record(body, call)
