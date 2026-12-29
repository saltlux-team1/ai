"""평가 채점 (IAPI-009). Spring JOB-10이 문항과 검색 방식마다 부른다."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_grader
from app.core.security import InternalCall, require_backend_call
from app.schemas.eval_grading import EvalGradingRequest, EvalGradingResponse
from app.services.eval_grading_service import Grader

router = APIRouter(tags=["평가"])


@router.post(
    "/eval-gradings",
    operation_id="gradeEvalAnswer",
    summary="평가 채점",
    response_model=EvalGradingResponse,
    response_model_by_alias=True,
)
async def grade_eval_answer(
    body: EvalGradingRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    grader: Annotated[Grader, Depends(get_grader)],
) -> EvalGradingResponse:
    return await grader.grade(body, call)
