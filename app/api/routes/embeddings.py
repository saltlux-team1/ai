"""임베딩 만들기 (IAPI-001). Spring JOB-02·JOB-05·API-036·API-049가 부른다."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_embedding_service
from app.core.security import InternalCall, require_backend_call
from app.schemas.embedding import EmbeddingRequest, EmbeddingResponse
from app.services.embedding_service import EmbeddingService

router = APIRouter(tags=["임베딩"])


@router.post(
    "/embeddings",
    operation_id="createEmbeddings",
    summary="임베딩",
    response_model=EmbeddingResponse,
    response_model_by_alias=True,
)
async def create_embeddings(
    body: EmbeddingRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
    service: Annotated[EmbeddingService, Depends(get_embedding_service)],
) -> EmbeddingResponse:
    return await service.embed(body, call)
