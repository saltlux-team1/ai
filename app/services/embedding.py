"""IAPI-001 임베딩. 글 여러 개를 벡터로 바꾼다. 저장은 부르는 쪽(Spring)이 한다.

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
    FakeEmbedder,
    OpenAiBatchEmbedder,
)

logger = logging.getLogger(__name__)

PURPOSE = "embedding"

# OpenAI 요청 한 번의 한도: 입력 2,048개, 합계 300,000토큰.
# 토큰 수는 UTF-8 바이트 수를 넘지 않으므로 바이트로 세면 한도를 넘지 않는다
MAX_BATCH_INPUTS = 2048
MAX_BATCH_BYTES = 300_000


def split_batches(inputs: list[EmbeddingInput]) -> Iterator[list[EmbeddingInput]]:
    """요청 순서를 지키며 제공사 한도 안으로 나눈다."""
    batch: list[EmbeddingInput] = []
    size = 0
    for item in inputs:
        item_size = len(item.text.encode())
        if batch and (
            len(batch) == MAX_BATCH_INPUTS or size + item_size > MAX_BATCH_BYTES
        ):
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += item_size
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
        self._timeout = timeout_seconds
        self._usd_per_mtok = usd_per_mtok

    async def embed(
        self, req: EmbeddingRequest, call: InternalCall
    ) -> EmbeddingResponse:
        # 의존성에서 던지면 본문 검증(422)보다 먼저 나가므로 여기서 확인한다
        if self._embedder is None:
            raise AiServerError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED, detail="OPENAI_API_KEY 없음"
            )
        vectors: list[EmbeddingVector] = []
        calls: list[AiCall] = []
        try:
            async with asyncio.timeout(self._timeout):
                for number, batch in enumerate(split_batches(req.inputs), start=1):
                    batch_vectors, record = await self._embed_batch(
                        self._embedder, batch, f"{PURPOSE}:{number}", req, call
                    )
                    vectors += batch_vectors
                    calls.append(record)
        except TimeoutError as e:
            raise AiServerError(
                ErrorCode.AI_TIMEOUT, detail=f"임베딩 {self._timeout}초 초과"
            ) from e
        return EmbeddingResponse(
            model=self._embedder.model,
            dimension=EMBEDDING_DIM,
            vectors=vectors,
            ai_calls=calls,
        )

    async def _embed_batch(
        self,
        embedder: BatchEmbedder,
        batch: list[EmbeddingInput],
        call_ref: str,
        req: EmbeddingRequest,
        call: InternalCall,
    ) -> tuple[list[EmbeddingVector], AiCall]:
        watch = Stopwatch()
        result = "failed"
        try:
            out = await embedder.embed_batch([item.text for item in batch])
            result = "success"
        except AiServerError as e:
            result = e.code.name
            raise
        except asyncio.CancelledError:  # 전체 시간 제한에 걸림
            result = "cancelled"
            raise
        finally:
            _log_call(batch, call_ref, req, call, embedder.model, watch, result)

        record = ai_call(
            call_ref=call_ref,
            purpose=PURPOSE,
            model=embedder.model,
            trace_id=call.trace_id,
            watch=watch,
            input_tokens=out.input_tokens,
            # ai_calls.cost_usd numeric(12,6)
            cost_usd=round(out.input_tokens * self._usd_per_mtok / 1_000_000, 6),
        )
        vectors = [
            EmbeddingVector(ref=item.ref, vector=vector)
            for item, vector in zip(batch, out.vectors, strict=True)
        ]
        return vectors, record


def _log_call(
    batch: list[EmbeddingInput],
    call_ref: str,
    req: EmbeddingRequest,
    call: InternalCall,
    model: str,
    watch: Stopwatch,
    result: str,
) -> None:
    entry = {
        "companyId": req.scope.company_id,
        "handoverId": req.scope.handover_id,
        "traceId": call.trace_id,
        "callRef": call_ref,
        "purpose": req.purpose.value,
        "model": model,
        "sentAt": watch.sent_at.isoformat(),
        "totalMs": watch.elapsed_ms,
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
def _openai_embedder() -> OpenAiBatchEmbedder:
    """프로세스에서 한 번만 만들어 연결을 다시 쓴다."""
    s = get_settings()
    client = openai.AsyncOpenAI(
        api_key=s.openai_api_key.get_secret_value(),
        # 전체 시간 제한은 서비스가 맡는다. 재시도는 Spring이 한다
        timeout=s.embedding_timeout_seconds,
        max_retries=0,
    )
    return OpenAiBatchEmbedder(client, s.embedding_model)


def get_embedding_service() -> EmbeddingService:
    s = get_settings()
    if s.fake_ai:
        return EmbeddingService(
            FakeEmbedder(), timeout_seconds=s.embedding_timeout_seconds
        )
    return EmbeddingService(
        _openai_embedder() if s.openai_api_key else None,
        timeout_seconds=s.embedding_timeout_seconds,
        usd_per_mtok=s.openai_embedding_usd_per_mtok,
    )
