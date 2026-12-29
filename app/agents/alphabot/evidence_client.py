"""알파봇의 IAPI-012 근거 찾기 클라이언트 (AI 서버 -> Spring)."""

import logging
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from app.agents.alphabot.models import EvidenceCandidate
from app.core.exceptions import AiServerError, ErrorCode
from app.schemas.common import EvidenceRef
from app.shared.evidence_client import EvidenceQuery

logger = logging.getLogger(__name__)

SEARCH_PATH = "/internal/v1/evidence-searches"
SEARCH_TIMEOUT_SECONDS = 10.0


class EvidenceSearcher(Protocol):
    async def search(
        self, query: EvidenceQuery, *, run_scope: str, trace_id: str
    ) -> list[EvidenceCandidate]: ...


class _Source(BaseModel):
    date: str | None = None


class _Candidate(BaseModel):
    evidence: EvidenceRef
    text: str
    source: _Source


class _SearchResponse(BaseModel):
    candidates: list[_Candidate]


# TODO(suyoungbang): shared/evidence_client.py의 HttpEvidenceClient로 합치기
#   - 409, 403에 돌려주는 오류 코드와 제한 시간이 달라 동작이 바뀌므로 따로 한다
class HttpEvidenceSearcher:
    """어떤 이유로 실패해도 EVIDENCE_STORE_UNAVAILABLE로 알린다."""

    def __init__(self, http: httpx.AsyncClient, service_token: str) -> None:
        self._http = http
        self._service_token = service_token

    async def search(
        self, query: EvidenceQuery, *, run_scope: str, trace_id: str
    ) -> list[EvidenceCandidate]:
        response = await self._send(query, run_scope=run_scope, trace_id=trace_id)
        candidates = _parse_candidates(response)
        logger.info(
            "IAPI-012 응답: traceId=%s candidates=%d", trace_id, len(candidates)
        )

        return candidates

    async def _send(
        self, query: EvidenceQuery, *, run_scope: str, trace_id: str
    ) -> httpx.Response:
        body = {
            "scope": {"companyId": query.company_id, "handoverId": query.handover_id},
            "conversationId": query.conversation_id,
            "queryText": query.query_text,
            "queryVector": query.query_vector,
            "limit": query.limit,
        }
        headers = {
            "Authorization": f"Bearer {self._service_token}",
            "X-Run-Scope": run_scope,
            "X-Trace-Id": trace_id,
        }

        try:
            response = await self._http.post(
                SEARCH_PATH, json=body, headers=headers, timeout=SEARCH_TIMEOUT_SECONDS
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise _unavailable(
                f"IAPI-012 호출 실패 (HTTP {e.response.status_code})"
            ) from e
        except httpx.RequestError as e:
            raise _unavailable("IAPI-012에 연결하지 못했습니다") from e

        return response


def _parse_candidates(response: httpx.Response) -> list[EvidenceCandidate]:
    try:
        parsed = _SearchResponse.model_validate_json(response.content)
    except ValidationError as e:
        raise _unavailable("IAPI-012 응답 형식이 올바르지 않습니다") from e

    return [
        EvidenceCandidate(
            kind=candidate.evidence.kind,
            id=candidate.evidence.id,
            text=candidate.text,
            date=candidate.source.date,
        )
        for candidate in parsed.candidates
    ]


def _unavailable(detail: str) -> AiServerError:
    return AiServerError(ErrorCode.EVIDENCE_STORE_UNAVAILABLE, detail=detail)
