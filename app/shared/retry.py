"""외부 모델 호출 재시도 (QUR-001①: 일시적 오류에 한해 총 2회, 1초 간격).

SDK 자체 재시도는 끄고(max_retries=0) 이 함수 하나로 맞춘다. 요청 전체 시간 제한은
호출하는 쪽의 asyncio.timeout이 맡는다.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

import openai

from app.core.exceptions import AiServerError, ErrorCode

logger = logging.getLogger(__name__)

_TRANSIENT = (
    openai.APIConnectionError,  # APITimeoutError 포함
    openai.RateLimitError,
    openai.InternalServerError,
)


def to_ai_error(e: Exception) -> AiServerError:
    """제공사 오류를 API 명세 오류 코드로 바꾼다."""
    if isinstance(e, AiServerError):
        return e
    if isinstance(e, openai.RateLimitError):
        return AiServerError(ErrorCode.AI_PROVIDER_LIMIT, detail=type(e).__name__)
    if isinstance(
        e,
        openai.AuthenticationError
        | openai.PermissionDeniedError
        | openai.NotFoundError,
    ):
        # 키가 틀렸거나 모델 이름이 없음
        return AiServerError(
            ErrorCode.AI_PROVIDER_UNCONFIGURED, detail=type(e).__name__
        )
    if isinstance(e, _TRANSIENT):
        return AiServerError(ErrorCode.AI_UNAVAILABLE, detail=type(e).__name__)
    if isinstance(e, openai.APIStatusError):
        return AiServerError(ErrorCode.INTERNAL, detail=f"provider {e.status_code}")
    return AiServerError(ErrorCode.INTERNAL, detail=type(e).__name__)


async def call_with_retry[T](
    fn: Callable[[], Awaitable[T]], *, attempts: int, wait_seconds: float
) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except _TRANSIENT as e:
            if attempt == attempts:
                raise to_ai_error(e) from e
            logger.warning("일시적 오류, %s초 뒤 다시 시도: %s", wait_seconds, e)
            await asyncio.sleep(wait_seconds)
        except openai.OpenAIError as e:
            raise to_ai_error(e) from e
    raise AssertionError("unreachable")
