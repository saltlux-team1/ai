"""LangSmith SDK 예외를 명세 오류 코드(LANGSMITH_*)로 바꾼다. IAPI-010, IAPI-011이 함께 쓴다."""

from collections.abc import Awaitable

import httpx
import requests
from langsmith import _exceptions as api_errors
from langsmith import utils as langsmith_utils

from app.core.exceptions import AiServerError, ErrorCode

_TIMEOUTS = (
    api_errors.APITimeoutError,
    langsmith_utils.LangSmithRequestTimeout,
    httpx.TimeoutException,
    requests.Timeout,
)


def to_langsmith_error(error: Exception) -> AiServerError:
    """상세 내용은 로그(detail)에만 남긴다."""
    is_timeout = isinstance(error, _TIMEOUTS)
    code = (
        ErrorCode.LANGSMITH_TIMEOUT if is_timeout else ErrorCode.LANGSMITH_UNAVAILABLE
    )

    return AiServerError(code, detail=f"{type(error).__name__}: {error}")


async def langsmith_guard[T](work: Awaitable[T]) -> T:
    try:
        return await work
    except AiServerError:
        raise
    except Exception as e:  # SDK가 던지는 예외 종류가 정해져 있지 않아 모두 바꾼다
        raise to_langsmith_error(e) from e
