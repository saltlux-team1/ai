"""자료 그래프 추출 실행과 응답 조립 (IAPI-002)."""

import asyncio
from collections.abc import Callable

from langchain_core.messages import AIMessage, BaseMessage

from app.core.config import Settings
from app.core.exceptions import AiServerError, ErrorCode
from app.llm_tasks.graph_extraction.fakes import extract_fixture_facts
from app.llm_tasks.graph_extraction.llm import GraphExtractionModel
from app.llm_tasks.graph_extraction.outputs import ModelExtraction, validate_model_facts
from app.llm_tasks.graph_extraction.prompts.messages import (
    PROMPT_VERSION,
    build_messages,
)
from app.schemas.common import AiCall
from app.schemas.graph_extraction import GraphExtractionRequest, GraphExtractionResponse
from app.shared.ai_calls import Stopwatch, ai_call
from app.shared.retry import call_with_retry

# Spring의 읽기 제한 120초보다 먼저 끝낸다.
_REQUEST_TIMEOUT_SECONDS = 115


class GraphExtractionService:
    def __init__(
        self,
        settings: Settings,
        get_model: Callable[[], GraphExtractionModel],
    ) -> None:
        self._settings = settings
        self._get_model = get_model

    async def extract_graph(
        self, request: GraphExtractionRequest, trace_id: str
    ) -> GraphExtractionResponse:
        if not request.chunks or not request.questions:
            return GraphExtractionResponse()
        if self._settings.fake_ai:
            return GraphExtractionResponse(facts=extract_fixture_facts(request))
        if self._settings.openai_api_key is None:
            raise AiServerError(ErrorCode.AI_PROVIDER_UNCONFIGURED)

        messages = build_messages(request)
        stopwatch = Stopwatch()
        output = await self._request_model_output(messages)
        parsed = output.get("parsed")
        raw_message = output.get("raw")
        if not isinstance(parsed, ModelExtraction) or not isinstance(
            raw_message, AIMessage
        ):
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID)

        facts = validate_model_facts(request, parsed)
        call = self._build_ai_call(raw_message, trace_id, stopwatch)

        return GraphExtractionResponse(facts=facts, ai_calls=[call])

    async def _request_model_output(
        self, messages: list[BaseMessage]
    ) -> dict[str, object]:
        try:
            async with asyncio.timeout(_REQUEST_TIMEOUT_SECONDS):
                return await call_with_retry(
                    lambda: self._get_model().ainvoke(messages),
                    attempts=self._settings.llm_retry_attempts,
                    wait_seconds=self._settings.llm_retry_wait_seconds,
                )
        except TimeoutError as e:
            raise AiServerError(ErrorCode.AI_TIMEOUT) from e

    def _build_ai_call(
        self, message: AIMessage, trace_id: str, stopwatch: Stopwatch
    ) -> AiCall:
        usage = message.usage_metadata or {}
        provider = message.response_metadata

        return ai_call(
            call_ref="c1",
            purpose="graph_extraction",
            model=provider.get("model_name") or self._settings.openai_model,
            trace_id=trace_id,
            watch=stopwatch,
            prompt_version=PROMPT_VERSION,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            cache_read_tokens=usage.get("input_token_details", {}).get("cache_read", 0),
            stop_reason=provider.get("finish_reason"),
        )
