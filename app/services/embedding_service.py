"""임베딩 만들기 (IAPI-001). 글 여러 개를 벡터로 바꾼다. 저장은 부르는 쪽(Spring)이 한다.

- 하나라도 실패하면 요청 전체가 실패한다 (일부만 돌려주지 않음).
- 여기서는 재시도하지 않는다. JOB-02·05가 총 3회(30초, 2분) 다시 부른다.
- 로그에는 조각 번호·글자 수·해시·결과만 남기고 글은 남기지 않는다 (DEC-SRV-08).
"""

import asyncio
import hashlib
import json
import logging
from collections.abc import Iterator
from functools import cache

import openai

from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.common import AiCall
from app.schemas.embedding import (
    EmbeddingInput,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingVector,
)
from app.shared.ai_calls import Stopwatch, ai_call
from app.shared.embedding import (
    EMBEDDING_DIM,
    BatchEmbedder,
    EmbeddingBatchResult,
    FakeEmbedder,
    OpenAiBatchEmbedder,
)

logger = logging.getLogger(__name__)

PURPOSE = "embedding"

# OpenAI 요청 한 번의 한도: 입력 2,048개, 합계 300,000토큰.
# 토큰 수는 UTF-8 바이트 수를 넘지 않으므로 바이트로 세면 한도를 넘지 않는다
MAX_BATCH_INPUTS = 2048
MAX_BATCH_BYTES = 300_000

TOKENS_PER_MTOK = 1_000_000
COST_DECIMAL_PLACES = 6  # ai_calls.cost_usd가 numeric(12,6)


def split_batches(inputs: list[EmbeddingInput]) -> Iterator[list[EmbeddingInput]]:
    """요청 순서를 지키며 제공사 한도 안으로 나눈다."""
    batch: list[EmbeddingInput] = []
    batch_bytes = 0

    for item in inputs:
        item_bytes = len(item.text.encode())
        is_full = (
            len(batch) == MAX_BATCH_INPUTS or batch_bytes + item_bytes > MAX_BATCH_BYTES
        )
        if batch and is_full:
            yield batch
            batch, batch_bytes = [], 0

        batch.append(item)
        batch_bytes += item_bytes

    if batch:
        yield batch


class EmbeddingService:
    def __init__(
        self,
        embedder: BatchEmbedder | None,
        *,
        timeout_seconds: float,
        usd_per_mtok: float = 0.0,
    ) -> None:
        self._embedder = embedder  # 키가 없으면 None
        self._timeout_seconds = timeout_seconds
        self._usd_per_mtok = usd_per_mtok

    async def embed(
        self, request: EmbeddingRequest, call: InternalCall
    ) -> EmbeddingResponse:
        # 의존성에서 던지면 본문 검증(422)보다 먼저 나가므로 여기서 확인한다
        if self._embedder is None:
            raise AiServerError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED, detail="OPENAI_API_KEY 없음"
            )

        try:
            async with asyncio.timeout(self._timeout_seconds):
                vectors, ai_calls = await self._embed_all(self._embedder, request, call)
        except TimeoutError as e:
            raise AiServerError(
                ErrorCode.AI_TIMEOUT, detail=f"임베딩 {self._timeout_seconds}초 초과"
            ) from e

        return EmbeddingResponse(
            model=self._embedder.model,
            dimension=EMBEDDING_DIM,
            vectors=vectors,
            ai_calls=ai_calls,
        )

    async def _embed_all(
        self, embedder: BatchEmbedder, request: EmbeddingRequest, call: InternalCall
    ) -> tuple[list[EmbeddingVector], list[AiCall]]:
        vectors: list[EmbeddingVector] = []
        ai_calls: list[AiCall] = []

        for number, batch in enumerate(split_batches(request.inputs), start=1):
            batch_vectors, batch_call = await self._embed_batch(
                embedder,
                batch,
                call_ref=f"{PURPOSE}:{number}",
                request=request,
                call=call,
            )
            vectors += batch_vectors
            ai_calls.append(batch_call)

        return vectors, ai_calls

    async def _embed_batch(
        self,
        embedder: BatchEmbedder,
        batch: list[EmbeddingInput],
        *,
        call_ref: str,
        request: EmbeddingRequest,
        call: InternalCall,
    ) -> tuple[list[EmbeddingVector], AiCall]:
        stopwatch = Stopwatch()
        result = "failed"
        try:
            batch_result = await embedder.embed_batch([item.text for item in batch])
            result = "success"
        except AiServerError as e:
            result = e.code.name
            raise
        except asyncio.CancelledError:  # 전체 시간 제한에 걸림
            result = "cancelled"
            raise
        finally:
            _log_call(
                batch,
                call_ref=call_ref,
                request=request,
                call=call,
                model=embedder.model,
                stopwatch=stopwatch,
                result=result,
            )

        batch_call = ai_call(
            call_ref=call_ref,
            purpose=PURPOSE,
            model=embedder.model,
            trace_id=call.trace_id,
            watch=stopwatch,
            input_tokens=batch_result.input_tokens,
            cost_usd=self._calculate_cost_usd(batch_result.input_tokens),
        )

        return _to_vectors(batch, batch_result), batch_call

    def _calculate_cost_usd(self, input_tokens: int) -> float:
        cost_usd = input_tokens * self._usd_per_mtok / TOKENS_PER_MTOK

        return round(cost_usd, COST_DECIMAL_PLACES)


def _to_vectors(
    batch: list[EmbeddingInput], batch_result: EmbeddingBatchResult
) -> list[EmbeddingVector]:
    return [
        EmbeddingVector(ref=item.ref, vector=vector)
        for item, vector in zip(batch, batch_result.vectors, strict=True)
    ]


def _log_call(
    batch: list[EmbeddingInput],
    *,
    call_ref: str,
    request: EmbeddingRequest,
    call: InternalCall,
    model: str,
    stopwatch: Stopwatch,
    result: str,
) -> None:
    entry = {
        "companyId": request.scope.company_id,
        "handoverId": request.scope.handover_id,
        "traceId": call.trace_id,
        "callRef": call_ref,
        "purpose": request.purpose.value,
        "model": model,
        "sentAt": stopwatch.sent_at.isoformat(),
        "totalMs": stopwatch.elapsed_ms,
        "result": result,
        "inputs": [
            {
                "ref": item.ref,
                "chars": len(item.text),
                "sha256": hashlib.sha256(item.text.encode()).hexdigest(),
            }
            for item in batch
        ],
    }
    logger.info("임베딩 호출 %s", json.dumps(entry, ensure_ascii=False))


@cache
def _get_openai_embedder() -> OpenAiBatchEmbedder:
    """프로세스에서 한 번만 만들어 연결을 다시 쓴다."""
    settings = get_settings()
    client = openai.AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        # 전체 시간 제한은 서비스가 맡는다. 재시도는 Spring이 한다
        timeout=settings.embedding_timeout_seconds,
        max_retries=0,
    )

    return OpenAiBatchEmbedder(client, settings.embedding_model)


def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    if settings.fake_ai:
        return EmbeddingService(
            FakeEmbedder(), timeout_seconds=settings.embedding_timeout_seconds
        )

    return EmbeddingService(
        _get_openai_embedder() if settings.openai_api_key else None,
        timeout_seconds=settings.embedding_timeout_seconds,
        usd_per_mtok=settings.openai_embedding_usd_per_mtok,
    )
