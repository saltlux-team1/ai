"""리랭커 (제공사 미정). 후보를 질문과의 관련도로 다시 정렬한다."""

from dataclasses import dataclass
from typing import Protocol

from app.shared.evidence_client import Candidate


@dataclass(frozen=True)
class RerankResult:
    candidates: list[Candidate]  # 관련도 높은 순, score는 리랭커 점수
    model: str
    input_tokens: int


class Reranker(Protocol):
    async def rerank(
        self, query: str, candidates: list[Candidate], top_k: int
    ) -> RerankResult: ...


class PassthroughReranker:
    """제공사가 정해지기 전. 검색 점수 순서를 그대로 두고 상위 k개만 남긴다.

    외부 호출이 없으므로 aiCalls의 rerank 항목은 model=passthrough, 토큰 0으로 남는다.
    """

    model = "passthrough"

    async def rerank(
        self, query: str, candidates: list[Candidate], top_k: int
    ) -> RerankResult:
        ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
        return RerankResult(
            candidates=ordered[:top_k], model=self.model, input_tokens=0
        )


FakeReranker = PassthroughReranker  # 테스트·가짜 모드
