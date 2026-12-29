"""최신본 그룹 나누기 (IAPI-003). Spring JOB-04가 부른다."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_latest_grouping_service
from app.core.security import InternalCall, require_backend_call
from app.schemas.latest_grouping import LatestGroupingRequest, LatestGroupingResponse
from app.services.latest_grouping_service import LatestGroupingService

router = APIRouter(tags=["최신본"])


@router.post(
    "/latest-groupings",
    operation_id="groupLatestValues",
    summary="최신본 그룹 나누기",
    response_model=LatestGroupingResponse,
    response_model_by_alias=True,
)
async def group_latest_values(
    body: LatestGroupingRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    service: Annotated[LatestGroupingService, Depends(get_latest_grouping_service)],
) -> LatestGroupingResponse:
    return await service.group(body, call)
