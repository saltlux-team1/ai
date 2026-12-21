"""IAPI-012 근거 찾기 클라이언트 (AI 서버 → Spring). 알파봇·베타봇이 같이 쓴다.

응답 형식: API 명세 IAPI-012 200 예시 + 평가용 docId·startChar·endChar.
"""

import datetime as dt
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import httpx

from app.core.exceptions import AiServerError, ErrorCode
from app.schemas.common import CamelModel, EvidenceKind, EvidenceRef


class SourceKind(StrEnum):
    MATERIAL = "material"  # 자료 조각
    APPROVED = "approved"  # 승인본 항목


class Source(CamelModel):
    kind: SourceKind
    file_name: str | None = None
    location: str | None = None
    date: dt.date | None = None


class Candidate(CamelModel):
    evidence: EvidenceRef
    text: str
    source: Source
    score: float
    # 검색 평가용 위치 (EVAL-001). 명세 예시에는 없는 추가 필드
    doc_id: str | None = None
    start_char: int | None = None
    end_char: int | None = None

    @property
    def ref_key(self) -> str:
        """근거를 한 줄로 가리키는 값. 예: chunk:7002 (toolCalls.targetId와 같은 형식)"""
        return f"{self.evidence.kind}:{self.evidence.id}"


@dataclass(frozen=True)
class EvidenceQuery:
    company_id: str
    handover_id: str
    conversation_id: str
    query_text: str
    query_vector: list[float]
    limit: int


class EvidenceClient(Protocol):
    async def search(
        self, query: EvidenceQuery, *, run_scope: str, trace_id: str
    ) -> list[Candidate]: ...


class _SearchResponse(CamelModel):
    candidates: list[Candidate]


class HttpEvidenceClient:
    """Spring IAPI-012 POST /internal/v1/evidence-searches.

    재시도하지 않는다(내부 조회는 외부 모델 재시도와 별개, 1회). 오류는 명세 코드로 바꾼다.
    """

    PATH = "/internal/v1/evidence-searches"

    def __init__(self, http: httpx.AsyncClient, service_token: str) -> None:
        self.http = http  # base_url·timeout은 만드는 쪽에서 정한다
        self.service_token = service_token

    async def search(
        self, query: EvidenceQuery, *, run_scope: str, trace_id: str
    ) -> list[Candidate]:
        body = {
            "scope": {"companyId": query.company_id, "handoverId": query.handover_id},
            "conversationId": query.conversation_id,
            "queryText": query.query_text,
            "queryVector": query.query_vector,
            "limit": query.limit,
        }
        headers = {
            "Authorization": f"Bearer {self.service_token}",
            "X-Run-Scope": run_scope,
            "X-Trace-Id": trace_id,
        }
        try:
            r = await self.http.post(self.PATH, json=body, headers=headers)
        except httpx.HTTPError as e:  # 연결 실패·시간 초과
            raise AiServerError(
                ErrorCode.EVIDENCE_STORE_UNAVAILABLE, detail=type(e).__name__
            ) from e

        if r.status_code == 200:
            try:
                return _SearchResponse.model_validate_json(r.content).candidates
            except ValueError as e:
                raise AiServerError(
                    ErrorCode.INTERNAL, detail="IAPI-012 응답 형식 불일치"
                ) from e
        code = _business_code(r)
        if r.status_code == 409:
            raise AiServerError(ErrorCode.HANDOVER_UNAVAILABLE, detail=code)
        if r.status_code == 403:
            raise AiServerError(ErrorCode.GRAPH_SCOPE_MISMATCH, detail=code)
        if r.status_code == 503:
            raise AiServerError(ErrorCode.EVIDENCE_STORE_UNAVAILABLE, detail=code)
        # 401·422 등은 우리 쪽 설정·요청 문제
        raise AiServerError(
            ErrorCode.INTERNAL, detail=f"IAPI-012 {r.status_code} {code}"
        )


def _business_code(r: httpx.Response) -> str | None:
    try:
        return r.json().get("businessCode")
    except ValueError:
        return None


class FakeEvidenceClient:
    """Spring 없이 개발·테스트용. 메모리의 조각에서 단어가 겹치는 정도로 고른다."""

    def __init__(self, corpus: list[Candidate] | None = None) -> None:
        self.corpus = SAMPLE_CORPUS if corpus is None else corpus

    async def search(
        self, query: EvidenceQuery, *, run_scope: str, trace_id: str
    ) -> list[Candidate]:
        words = set(query.query_text.split())
        scored = []
        for c in self.corpus:
            overlap = len(words & set(c.text.split()))
            if overlap:
                scored.append(c.model_copy(update={"score": overlap / len(words)}))
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[: query.limit]


# API 명세 IAPI-012 예시의 자료 조각. FAKE_AI=true로 띄웠을 때 기본 데이터
SAMPLE_CORPUS = [
    Candidate(
        evidence=EvidenceRef(kind=EvidenceKind.CHUNK, id="7002"),
        text="거래처 한빛상사 단가는 2026-11-03 결정으로 1,200원이다.",
        source=Source(
            kind=SourceKind.MATERIAL,
            file_name="단가표.xlsx",
            location="2행",
            date=dt.date(2026, 11, 3),
        ),
        score=0.0,
    ),
    Candidate(
        evidence=EvidenceRef(kind=EvidenceKind.CHUNK, id="7001"),
        text="거래처 한빛상사의 이전 단가는 1,100원이다.",
        source=Source(
            kind=SourceKind.MATERIAL,
            file_name="이전단가표.xlsx",
            location="2행",
            date=dt.date(2026, 6, 1),
        ),
        score=0.0,
    ),
]
