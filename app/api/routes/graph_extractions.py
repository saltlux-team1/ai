import hmac
import time
from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall, require_backend_call
from app.schemas.graph_extraction import GraphExtractionRequest, GraphExtractionResponse
from app.services.graph_extraction_service import extract_graph

router = APIRouter()


def _require_material_scope(
    call: InternalCall, request: GraphExtractionRequest
) -> None:
    secret = get_settings().graph_extraction_scope_secret
    if secret is None:
        raise AiServerError(ErrorCode.AI_PROVIDER_UNCONFIGURED)

    payload, separator, signature = call.run_scope.rpartition(".")
    if not separator or len(signature) != 64 or not signature.isascii():
        raise AiServerError(ErrorCode.RUN_SCOPE_INVALID)
    expected = hmac.digest(
        secret.get_secret_value().encode(), payload.encode(), "sha256"
    )
    if not hmac.compare_digest(signature, expected.hex()):
        raise AiServerError(ErrorCode.RUN_SCOPE_INVALID)

    claims = payload.split("/")
    if len(claims) != 6:
        raise AiServerError(ErrorCode.RUN_SCOPE_INVALID)
    action, company_id, handover_id, material_id, run_id, expires_at = claims
    if (
        not run_id
        or not expires_at.isascii()
        or not expires_at.isdecimal()
        or len(expires_at) > 19
        or int(expires_at) <= time.time()
    ):
        raise AiServerError(ErrorCode.RUN_SCOPE_INVALID)
    if (action, company_id, handover_id, material_id) != (
        "extract_graph",
        request.scope.company_id,
        request.scope.handover_id,
        request.material_id,
    ):
        raise AiServerError(ErrorCode.GRAPH_SCOPE_MISMATCH)


@router.post("/graph-extractions")
async def graph_extractions(
    request: GraphExtractionRequest,
    call: Annotated[InternalCall, Depends(require_backend_call)],
) -> GraphExtractionResponse:
    _require_material_scope(call, request)
    return await extract_graph(request, call.trace_id)
