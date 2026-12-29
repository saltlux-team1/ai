"""임베딩. 색인(자료 처리)과 같은 모델·차원이어야 한다 (chunks.embedding halfvec(3072))."""

import hashlib
import math
from dataclasses import dataclass
from typing import Protocol

import openai
from langchain_core.embeddings import Embeddings

from app.core.exceptions import AiServerError, ErrorCode
from app.shared.retry import call_with_retry, to_ai_error

EMBEDDING_DIM = 3072


@dataclass(frozen=True)
class EmbeddingResult:
    vector: list[float]
    model: str
    input_tokens: int


class Embedder(Protocol):
    async def embed(self, text: str) -> EmbeddingResult: ...


@dataclass(frozen=True)
class EmbeddingBatchResult:
    vectors: list[list[float]]  # 보낸 글과 같은 순서
    input_tokens: int


class BatchEmbedder(Protocol):
    model: str

    async def embed_batch(self, texts: list[str]) -> EmbeddingBatchResult: ...


class OpenAiBatchEmbedder:
    """글 여러 개를 요청 한 번으로 임베딩한다 (IAPI-001). 재시도하지 않는다.

    사용 토큰 수가 필요해서 LangChain 대신 OpenAI SDK를 바로 쓴다.
    """

    def __init__(self, client: openai.AsyncOpenAI, model: str) -> None:
        self.client = client  # timeout·max_retries는 만드는 쪽에서 정한다
        self.model = model

    async def embed_batch(self, texts: list[str]) -> EmbeddingBatchResult:
        try:
            response = await self.client.embeddings.create(
                model=self.model, input=texts
            )
        except openai.APITimeoutError as e:
            raise AiServerError(ErrorCode.AI_TIMEOUT, detail=type(e).__name__) from e
        except openai.OpenAIError as e:
            raise to_ai_error(e) from e
        except ValueError as e:  # SDK가 빈 응답을 받으면 던진다
            raise AiServerError(
                ErrorCode.AI_OUTPUT_INVALID, detail="임베딩 응답을 읽지 못함"
            ) from e

        embeddings = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in embeddings] != list(range(len(texts))):
            raise AiServerError(
                ErrorCode.AI_OUTPUT_INVALID,
                detail=f"임베딩 {len(embeddings)}개 != 요청 {len(texts)}개",
            )

        for item in embeddings:
            if len(item.embedding) != EMBEDDING_DIM:
                raise AiServerError(
                    ErrorCode.AI_OUTPUT_INVALID,
                    detail=f"임베딩 차원 {len(item.embedding)} != {EMBEDDING_DIM}",
                )

        return EmbeddingBatchResult(
            vectors=[item.embedding for item in embeddings],
            input_tokens=response.usage.prompt_tokens,
        )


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

    async def embed_batch(self, texts: list[str]) -> EmbeddingBatchResult:
        results = [await self.embed(text) for text in texts]
        return EmbeddingBatchResult(
            vectors=[r.vector for r in results],
            input_tokens=sum(r.input_tokens for r in results),
        )
