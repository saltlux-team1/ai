"""AI 호출(aiCalls)과 검색(toolCalls) 기록 만들기. Spring이 받아서 저장한다."""

from collections.abc import Awaitable
from datetime import datetime

from langchain_core.messages import AIMessage

from app.agents.alphabot.context import AlphaContext
from app.agents.alphabot.models import EvidenceCandidate, Pricing
from app.agents.alphabot.tools import FIND_EVIDENCE
from app.schemas.common import AiCall, ToolCall
from app.shared.ai_calls import Stopwatch, ai_call

TOKENS_PER_PRICE_UNIT = 1_000_000  # 단가는 1M 토큰 기준이다


class CallRecorder:
    """노드 하나에서 부른 모델 호출을 모은다."""

    def __init__(
        self, context: AlphaContext, *, owner: str, previous_count: int = 0
    ) -> None:
        """owner는 호출한 문항이나 단계. previous_count는 owner가 앞에서 부른 횟수."""
        self.ai_calls: list[AiCall] = []
        self._context = context
        self._owner = owner
        self._previous_count = previous_count

    async def run(self, reply: Awaitable[AIMessage], prompt_version: str) -> AIMessage:
        """모델 답을 기다리고 걸린 시간과 토큰을 기록한다."""
        watch = Stopwatch()
        message = await reply

        # 문항을 동시에 처리해 번호만 쓰면 겹친다. 응답 안에서 겹치면 Spring이 저장하지 못한다
        number = self._previous_count + len(self.ai_calls) + 1
        self.ai_calls.append(
            _to_ai_call(
                message,
                self._context,
                call_ref=f"{self._owner}-c{number}",
                prompt_version=prompt_version,
                watch=watch,
            )
        )

        return message


def to_tool_call(
    candidates: list[EvidenceCandidate],
    context: AlphaContext,
    *,
    call_ref: str,
    limit: int,
    called_at: datetime,
) -> ToolCall:
    """근거 찾기 기록. 검색 문장은 자료 내용이 섞일 수 있어 남기지 않는다."""
    top = candidates[0] if candidates else None

    return ToolCall(
        call_ref=call_ref,  # 이 검색을 요청한 AI 호출
        conversation_id=context.conversation_id,
        tool_name=FIND_EVIDENCE,
        target_id=f"{top.kind}:{top.id}" if top else None,
        arguments={"limit": limit},
        result="success",
        called_at=called_at,
    )


def _to_ai_call(
    message: AIMessage,
    context: AlphaContext,
    *,
    call_ref: str,
    prompt_version: str,
    watch: Stopwatch,
) -> AiCall:
    usage = message.usage_metadata or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    cached_tokens = usage.get("input_token_details", {}).get("cache_read", 0)
    metadata = message.response_metadata or {}

    return ai_call(
        call_ref=call_ref,
        purpose=context.purpose,
        model=metadata.get("model_name") or context.deps.model_name,
        trace_id=context.trace_id,
        watch=watch,
        prompt_version=prompt_version,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cached_tokens,
        cost_usd=calculate_cost(
            context.deps.pricing,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
        ),
        # 도구를 묶은 호출은 Responses API로 나가 finish_reason 대신 status가 온다
        stop_reason=metadata.get("finish_reason") or metadata.get("status"),
    )


def calculate_cost(
    pricing: Pricing, *, input_tokens: int, cached_tokens: int, output_tokens: int
) -> float:
    # input_tokens에 캐시된 토큰도 들어 있어 빼고 계산한다
    cost_usd = (
        (input_tokens - cached_tokens) * pricing.input
        + cached_tokens * pricing.cached_input
        + output_tokens * pricing.output
    ) / TOKENS_PER_PRICE_UNIT

    return round(cost_usd, 8)
