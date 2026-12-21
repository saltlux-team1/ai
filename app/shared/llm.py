"""OpenAI 채팅 모델을 JSON 응답으로 한 번 부르는 공통 모듈.

- 제공사 예외를 API 명세 오류 코드(AI_*)로 바꾼다.
- 호출 한 번마다 ai_calls(TBL-030)에 넣을 AiCall 기록을 만든다.
- 재시도는 하지 않는다. 부르는 쪽이 오류 코드의 retryable을 보고 정한다.
"""

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import openai
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.core.config import Settings
from app.core.exceptions import AiServerError, ErrorCode
from app.schemas.common import AiCall


def to_ai_error(e: openai.OpenAIError) -> AiServerError:
    """OpenAI 예외 → 명세 오류 코드. 상세 내용은 로그(detail)에만 남긴다."""
    detail = f"{type(e).__name__}: {e}"
    # APITimeoutError 는 APIConnectionError 의 하위 클래스라 먼저 본다
    if isinstance(e, openai.APITimeoutError):
        return AiServerError(ErrorCode.AI_TIMEOUT, detail)
    if isinstance(e, openai.APIConnectionError):
        return AiServerError(ErrorCode.AI_UNAVAILABLE, detail)
    if isinstance(e, openai.RateLimitError):
        return AiServerError(ErrorCode.AI_PROVIDER_LIMIT, detail)
    # 키가 틀렸거나 모델이 없음 = 설정 문제
    if isinstance(
        e,
        openai.AuthenticationError
        | openai.PermissionDeniedError
        | openai.NotFoundError,
    ):
        return AiServerError(ErrorCode.AI_PROVIDER_UNCONFIGURED, detail)
    if isinstance(e, openai.APIStatusError) and e.status_code >= 500:
        return AiServerError(ErrorCode.AI_UNAVAILABLE, detail)
    # 그 밖의 4xx 는 우리 요청이 틀린 것
    return AiServerError(ErrorCode.INTERNAL, detail)


@dataclass(frozen=True)
class JsonReply:
    data: dict[str, Any] | None  # JSON 객체로 읽지 못하면 None
    call: AiCall


class JsonChat:
    """시스템·사용자 메시지를 보내 JSON 객체 하나를 받는다."""

    def __init__(self, settings: Settings):
        if settings.openai_api_key is None or not settings.openai_model:
            raise AiServerError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED, "OPENAI_API_KEY 없음"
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
        sent_at = datetime.now(UTC)
        started = time.perf_counter()
        try:
            message: AIMessage = await self._model.ainvoke(
                [SystemMessage(system), HumanMessage(user)]
            )
        except openai.OpenAIError as e:
            raise to_ai_error(e) from e
        total_ms = int((time.perf_counter() - started) * 1000)

        data = _parse_object(message.content)
        usage = message.usage_metadata or {}
        details = usage.get("input_token_details") or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        meta = message.response_metadata or {}
        call = AiCall(
            call_ref=call_ref,
            purpose=purpose,
            model=meta.get("model_name") or self._settings.openai_model,
            prompt_version=prompt_version,
            reasoning_setting="none",
            sent_at=sent_at,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=details.get("cache_read", 0),
            cache_write_tokens=details.get("cache_creation", 0),
            cost_usd=self._cost(input_tokens, output_tokens),
            first_token_ms=None,  # 스트리밍하지 않음
            total_ms=total_ms,
            result="success" if data is not None else "output_invalid",
            stop_reason=meta.get("finish_reason"),
            trace_id=trace_id,
        )
        return JsonReply(data=data, call=call)

    def _cost(self, input_tokens: int, output_tokens: int) -> float:
        s = self._settings
        cost = (
            input_tokens * s.openai_input_usd_per_mtok
            + output_tokens * s.openai_output_usd_per_mtok
        ) / 1_000_000
        return round(cost, 6)  # ai_calls.cost_usd numeric(12,6)


def _parse_object(content: Any) -> dict[str, Any] | None:
    if not isinstance(content, str):
        return None
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
