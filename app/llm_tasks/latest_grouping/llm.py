"""값을 묶는 LLM 인터페이스와 실제 호출 (LangChain).

지시문과 메시지는 prompts/, 출력 형식은 outputs.py에 있다.
"""

from typing import Any, Protocol

import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from app.core.exceptions import AiServerError, ErrorCode
from app.llm_tasks.latest_grouping.models import (
    GroupingResult,
    LlmUsage,
    NumberedValue,
    Pricing,
)
from app.llm_tasks.latest_grouping.outputs import (
    GroupingOutput,
    create_output_type,
    to_value_groups,
)
from app.llm_tasks.latest_grouping.prompts.messages import build_grouping_messages
from app.shared.retry import to_ai_error

TOKENS_PER_PRICE_UNIT = 1_000_000  # 단가는 1M 토큰 기준이다
COST_DECIMAL_PLACES = 6  # ai_calls.cost_usd가 numeric(12,6)


class ValueGrouper(Protocol):
    async def group(self, values: list[NumberedValue]) -> GroupingResult:
        """같은 항목을 가리키는 값끼리 묶는다."""
        ...


class ChatValueGrouper:
    """LangChain 채팅 모델로 만든 실제 구현."""

    def __init__(
        self, llm: BaseChatModel, *, model_name: str, pricing: Pricing
    ) -> None:
        self._llm = llm
        self._model_name = model_name
        self._pricing = pricing

    async def group(self, values: list[NumberedValue]) -> GroupingResult:
        # 원본 메시지에 토큰 수와 끝난 이유가 있어 include_raw로 함께 받는다
        chain = self._llm.with_structured_output(
            create_output_type([value.ref for value in values]),
            method="json_schema",
            strict=True,
            include_raw=True,
        )
        result = await self._call_model(chain, build_grouping_messages(values))
        output = result["parsed"]
        if not isinstance(output, GroupingOutput):
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="구조화 출력")

        return GroupingResult(
            groups=to_value_groups(output), usage=self._to_usage(result["raw"])
        )

    async def _call_model(
        self, chain: Runnable, messages: list[BaseMessage]
    ) -> dict[str, Any]:
        # Spring 작업(JOB-04)이 다시 부르므로 여기서는 재시도하지 않는다
        try:
            return await chain.ainvoke(messages)
        except openai.APITimeoutError as e:
            raise AiServerError(ErrorCode.AI_TIMEOUT, detail=type(e).__name__) from e
        except (
            openai.LengthFinishReasonError,
            openai.ContentFilterFinishReasonError,
            ValidationError,
        ) as e:  # 답이 중간에 끊겼거나 형식이 다르다. SDK가 답을 바로 읽어 예외를 던진다
            raise AiServerError(
                ErrorCode.AI_OUTPUT_INVALID, detail=type(e).__name__
            ) from e
        except openai.OpenAIError as e:
            raise to_ai_error(e) from e

    def _to_usage(self, message: AIMessage) -> LlmUsage:
        usage = message.usage_metadata or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        cached_tokens = usage.get("input_token_details", {}).get("cache_read", 0)

        # input_tokens에 캐시된 토큰도 들어 있어 빼고 계산한다
        cost_usd = (
            (input_tokens - cached_tokens) * self._pricing.input
            + cached_tokens * self._pricing.cached_input
            + output_tokens * self._pricing.output
        ) / TOKENS_PER_PRICE_UNIT

        metadata = message.response_metadata or {}

        return LlmUsage(
            model=metadata.get("model_name") or self._model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cached_tokens,
            cost_usd=round(cost_usd, COST_DECIMAL_PLACES),
            stop_reason=metadata.get("finish_reason"),
        )
