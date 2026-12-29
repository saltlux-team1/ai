"""평가 채점 모델 호출 (IAPI-009). OpenAI 채팅 모델에서 JSON 객체 하나를 받는다.

- 제공사 예외를 API 명세 오류 코드(AI_*)로 바꾼다.
- 재시도는 하지 않는다. 형식이 틀린 답도 다시 물어야 해서 채점 서비스가 함께 정한다.
"""

import json
from dataclasses import dataclass
from typing import Any, Protocol

import openai
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.core.config import Settings
from app.core.exceptions import AiServerError, ErrorCode
from app.schemas.common import AiCall
from app.shared.ai_calls import Stopwatch, ai_call

RESULT_SUCCESS = "success"
RESULT_OUTPUT_INVALID = "output_invalid"

TOKENS_PER_MTOK = 1_000_000
COST_DECIMAL_PLACES = 6  # ai_calls.cost_usd가 numeric(12,6)


@dataclass(frozen=True)
class JsonReply:
    data: dict[str, Any] | None  # JSON 객체로 읽지 못하면 None
    call: AiCall


class JsonChat(Protocol):
    """시스템, 사용자 메시지를 보내 JSON 객체 하나를 받는다. 실패하면 AiServerError."""

    async def ask(
        self,
        system: str,
        user: str,
        *,
        purpose: str,
        prompt_version: str,
        call_ref: str,
        trace_id: str,
    ) -> JsonReply: ...


class OpenAiJsonChat:
    def __init__(self, settings: Settings) -> None:
        if settings.openai_api_key is None or not settings.openai_model:
            raise AiServerError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED, detail="OPENAI_API_KEY 없음"
            )

        self._settings = settings
        self._model = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            timeout=settings.openai_timeout_seconds,
            max_retries=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    async def ask(
        self,
        system: str,
        user: str,
        *,
        purpose: str,
        prompt_version: str,
        call_ref: str,
        trace_id: str,
    ) -> JsonReply:
        stopwatch = Stopwatch()
        try:
            message: AIMessage = await self._model.ainvoke(
                [SystemMessage(system), HumanMessage(user)]
            )
        except openai.OpenAIError as e:
            raise to_ai_error(e) from e

        data = _parse_object(message.content)
        call = self._to_ai_call(
            message,
            stopwatch,
            purpose=purpose,
            prompt_version=prompt_version,
            call_ref=call_ref,
            trace_id=trace_id,
            result=RESULT_SUCCESS if data is not None else RESULT_OUTPUT_INVALID,
        )

        return JsonReply(data=data, call=call)

    def _to_ai_call(
        self,
        message: AIMessage,
        stopwatch: Stopwatch,
        *,
        purpose: str,
        prompt_version: str,
        call_ref: str,
        trace_id: str,
        result: str,
    ) -> AiCall:
        usage = message.usage_metadata or {}
        token_details = usage.get("input_token_details") or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        metadata = message.response_metadata or {}

        return ai_call(
            call_ref=call_ref,
            purpose=purpose,
            model=metadata.get("model_name") or self._settings.openai_model,
            trace_id=trace_id,
            watch=stopwatch,
            prompt_version=prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=token_details.get("cache_read", 0),
            cache_write_tokens=token_details.get("cache_creation", 0),
            cost_usd=self._calculate_cost_usd(input_tokens, output_tokens),
            result=result,
            stop_reason=metadata.get("finish_reason"),
        )

    def _calculate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        cost_usd = (
            input_tokens * self._settings.openai_input_usd_per_mtok
            + output_tokens * self._settings.openai_output_usd_per_mtok
        ) / TOKENS_PER_MTOK

        return round(cost_usd, COST_DECIMAL_PLACES)


def to_ai_error(error: openai.OpenAIError) -> AiServerError:
    """OpenAI 예외를 명세 오류 코드로 바꾼다. 상세 내용은 로그(detail)에만 남긴다.

    shared/retry.py와 달리 시간 초과를 AI_TIMEOUT으로 구분한다.
    """
    return AiServerError(
        _to_error_code(error), detail=f"{type(error).__name__}: {error}"
    )


def _to_error_code(error: openai.OpenAIError) -> ErrorCode:
    # APITimeoutError는 APIConnectionError의 하위 클래스라 먼저 본다
    if isinstance(error, openai.APITimeoutError):
        return ErrorCode.AI_TIMEOUT
    if isinstance(error, openai.APIConnectionError):
        return ErrorCode.AI_UNAVAILABLE
    if isinstance(error, openai.RateLimitError):
        return ErrorCode.AI_PROVIDER_LIMIT
    # 키가 틀렸거나 모델이 없는 설정 문제
    if isinstance(
        error,
        openai.AuthenticationError
        | openai.PermissionDeniedError
        | openai.NotFoundError,
    ):
        return ErrorCode.AI_PROVIDER_UNCONFIGURED
    if isinstance(error, openai.APIStatusError) and error.status_code >= 500:
        return ErrorCode.AI_UNAVAILABLE

    # 그 밖의 4xx는 우리 요청이 틀린 것
    return ErrorCode.INTERNAL


def _parse_object(content: Any) -> dict[str, Any] | None:
    if not isinstance(content, str):
        return None

    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return None

    return value if isinstance(value, dict) else None
