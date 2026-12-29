"""자료 그래프 추출 라우트 (IAPI-002)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_graph_extraction_service
from app.api.graph_extraction_scope import validate_material_scope
from app.core.security import InternalCall, require_backend_call
from app.schemas.graph_extraction import GraphExtractionRequest, GraphExtractionResponse
from app.services.graph_extraction_service import GraphExtractionService

router = APIRouter()


@router.post(
    "/graph-extractions",
    operation_id="graph_extractions_internal_v1_graph_extractions_post",
    summary="Graph Extractions",
    response_model=GraphExtractionResponse,
)
async def graph_extractions(
    request: GraphExtractionRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    service: Annotated[GraphExtractionService, Depends(get_graph_extraction_service)],
) -> GraphExtractionResponse:
    validate_material_scope(call, request)

    return await service.extract_graph(request, call.trace_id)
