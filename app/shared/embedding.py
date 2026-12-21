"""임베딩. 색인(자료 처리)과 같은 모델·차원이어야 한다 (chunks.embedding halfvec(3072))."""

import hashlib
import math
from dataclasses import dataclass
from typing import Protocol

from langchain_core.embeddings import Embeddings

from app.core.exceptions import AiServerError, ErrorCode
from app.shared.retry import call_with_retry

EMBEDDING_DIM = 3072


@dataclass(frozen=True)
class EmbeddingResult:
    vector: list[float]
    model: str
    input_tokens: int


class Embedder(Protocol):
    async def embed(self, text: str) -> EmbeddingResult: ...


class LangChainEmbedder:
    """LangChain Embeddings(기본 OpenAIEmbeddings)로 질문을 임베딩한다.

    LangChain은 임베딩 사용량을 돌려주지 않아 input_tokens는 0으로 남는다.
    실패하면 총 attempts회(간격 wait_seconds) 시도한다.
    """

    def __init__(
        self,
        embeddings: Embeddings,
        model: str,
        *,
        attempts: int = 2,
        wait_seconds: float = 1.0,
    ) -> None:
        self.embeddings = embeddings
        self.model = model
        self.attempts = attempts
        self.wait_seconds = wait_seconds

    async def embed(self, text: str) -> EmbeddingResult:
        vector = await call_with_retry(
            lambda: self.embeddings.aembed_query(text),
            attempts=self.attempts,
            wait_seconds=self.wait_seconds,
        )
        if len(vector) != EMBEDDING_DIM:
            raise AiServerError(
                ErrorCode.AI_OUTPUT_INVALID,
                detail=f"임베딩 차원 {len(vector)} != {EMBEDDING_DIM}",
            )
        return EmbeddingResult(vector=list(vector), model=self.model, input_tokens=0)


class FakeEmbedder:
    """키 없이 개발·테스트용. 같은 글이면 같은 벡터(단어 해시를 칸에 더함)."""

    model = "fake-embedding"

    async def embed(self, text: str) -> EmbeddingResult:
        vector = [0.0] * EMBEDDING_DIM
        words = text.split()
        for word in words:
            slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % EMBEDDING_DIM
            vector[slot] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return EmbeddingResult(
            vector=[v / norm for v in vector],
            model=self.model,
            input_tokens=len(words),
        )
