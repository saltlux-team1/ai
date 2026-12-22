"""Spring IAPI-012의 응답을 문항 에이전트가 읽는 근거 목록으로 바꾼다."""

import logging

import httpx
from pydantic import BaseModel, ValidationError

from app.agents.alphabot.question_agent import EvidenceCandidate, EvidenceSearch
from app.core.config import Settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.common import EvidenceRef, Scope

logger = logging.getLogger(__name__)


class EvidenceSource(BaseModel):
    date: str | None = None


class SearchCandidate(BaseModel):
    evidence: EvidenceRef
    text: str
    source: EvidenceSource


class SearchResponse(BaseModel):
    candidates: list[SearchCandidate]


def build_evidence_search(
    settings: Settings,
    *,
    scope: Scope,
    caller: InternalCall,
    conversation_id: str,
    query_vector: list[float],
) -> EvidenceSearch:
    """초안 요청의 범위와 헤더를 사용해 검색어마다 Spring을 호출한다."""

    if settings.ai_service_token is None:
        raise AiServerError(
            ErrorCode.AI_PROVIDER_UNCONFIGURED, detail="AI_SERVICE_TOKEN 설정이 필요합니다"
        )

    url = f"{settings.backend_base_url.rstrip('/')}/internal/v1/evidence-searches"
    headers = {
        "Authorization": f"Bearer {settings.ai_service_token.get_secret_value()}",
        "X-Run-Scope": caller.run_scope,
        "X-Trace-Id": caller.trace_id,
    }

    def search(query_text: str) -> list[EvidenceCandidate]:
        try:
            response = httpx.post(
                url,
                headers=headers,
                json={  
                    "scope": scope.model_dump(by_alias=True),
                    "conversationId": conversation_id,
                    "queryText": query_text,
                    "queryVector": query_vector,
                    "limit": 5,
                },
                timeout=10.0,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise AiServerError(
                ErrorCode.EVIDENCE_STORE_UNAVAILABLE,
                detail=f"IAPI-012 호출 실패 (HTTP {exc.response.status_code})",
            ) from exc
        except httpx.RequestError as exc:
            raise AiServerError(
                ErrorCode.EVIDENCE_STORE_UNAVAILABLE, detail="IAPI-012에 연결하지 못했습니다"
            ) from exc

        try:
            # spring이 돌려준 응답을 담아 result에 넣기.
            result = SearchResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise AiServerError(
                ErrorCode.EVIDENCE_STORE_UNAVAILABLE, detail="IAPI-012 응답 형식이 올바르지 않습니다"
            ) from exc

        logger.info("IAPI-012 응답: traceId=%s candidates=%d", caller.trace_id, len(result.candidates))
        return [
            {
                "kind": candidate.evidence.kind.value,
                "id": candidate.evidence.id,
                "text": candidate.text,
                "date": candidate.source.date,
            }
            for candidate in result.candidates
        ]

    return search
