"""LangSmith SDK 예외 → 명세 오류 코드(LANGSMITH_*)."""

from collections.abc import Awaitable

from app.core.exceptions import AiServerError, ErrorCode


def to_langsmith_error(e: Exception) -> AiServerError:
    """상세 내용은 로그(detail)에만 남긴다."""
    import httpx
    import requests
    from langsmith import _exceptions as api_errors
    from langsmith import utils as ls_utils

    timeouts = (
        api_errors.APITimeoutError,
        ls_utils.LangSmithRequestTimeout,
        httpx.TimeoutException,
        requests.Timeout,
    )
    code = (
        ErrorCode.LANGSMITH_TIMEOUT
        if isinstance(e, timeouts)
        else ErrorCode.LANGSMITH_UNAVAILABLE
    )
    return AiServerError(code, f"{type(e).__name__}: {e}")


async def langsmith_guard[T](work: Awaitable[T]) -> T:
    try:
        return await work
    except AiServerError:
        raise
    except Exception as e:  # SDK 가 던지는 모든 예외를 명세 코드로 바꾼다
        raise to_langsmith_error(e) from e
