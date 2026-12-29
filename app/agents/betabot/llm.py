"""베타봇 LLM 인터페이스와 실제 호출 (LangChain).

프롬프트는 prompts/, 도구는 tools.py, 출력 형식은 outputs.py에 있다.
"""

from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from app.agents.betabot.models import (
    AgentStep,
    AnswerDraft,
    ConflictDraft,
    LlmUsage,
    QueryPlan,
    SearchRequest,
    SearchRound,
)
from app.agents.betabot.outputs import AnswerOutput, QueryPlanOutput
from app.agents.betabot.prompts.messages import (
    BETA_PROMPT,
    BETA_VERSION,
    QUERY_PROMPT,
    QUERY_VERSION,
    build_beta_inputs,
    build_query_inputs,
)
from app.agents.betabot.tools import FindEvidence
from app.core.exceptions import AiServerError, ErrorCode
from app.schemas.beta_answer import HistoryTurn, Verdict
from app.shared.retry import call_with_retry

TOKENS_PER_PRICE_UNIT = 1_000_000  # 단가는 1M 토큰 기준이다


class BetaModel(Protocol):
    async def prepare(self, question: str, history: list[HistoryTurn]) -> QueryPlan:
        """업무 질문인지 판정하고, 앞 대화를 반영한 첫 검색 문장을 만든다."""
        ...

    async def agent_step(
        self,
        question: str,
        history: list[HistoryTurn],
        rounds: list[SearchRound],
        *,
        can_search: bool,
    ) -> AgentStep:
        """검색 결과를 보고 답하거나 다시 찾는다. can_search가 False면 답만 한다."""
        ...


@dataclass(frozen=True)
class Pricing:
    """1M 토큰당 USD. 모르면 0이고 costUsd도 0이 된다."""

    input: float = 0.0
    cached_input: float = 0.0
    output: float = 0.0


class ChatBetaModel:
    """LangChain 채팅 모델로 만든 실제 구현."""

    def __init__(
        self,
        llm: BaseChatModel,
        *,
        model_name: str,
        attempts: int = 2,
        wait_seconds: float = 1.0,
        pricing: Pricing = Pricing(),
    ) -> None:
        self.model_name = model_name
        self.attempts = attempts
        self.wait_seconds = wait_seconds
        self.pricing = pricing

        # 원본 메시지에 토큰 수와 끝난 이유가 있어 include_raw로 함께 받는다
        structured = {"method": "json_schema", "strict": True, "include_raw": True}

        # 질문 판정과 첫 검색 문장
        self._plan = QUERY_PROMPT | llm.with_structured_output(
            QueryPlanOutput, **structured
        )

        # 다시 찾기(도구 호출) 또는 최종 답(구조화 출력)
        self._search_or_answer = BETA_PROMPT | llm.bind_tools(
            [FindEvidence],
            response_format=AnswerOutput,
            strict=True,
            parallel_tool_calls=False,
        )

        # 검색을 다 썼을 때는 도구를 주지 않아 최종 답만 나오게 한다
        self._answer = BETA_PROMPT | llm.with_structured_output(
            AnswerOutput, **structured
        )

    async def prepare(self, question: str, history: list[HistoryTurn]) -> QueryPlan:
        result = await self._call(self._plan, build_query_inputs(question, history))
        plan: QueryPlanOutput = _get_parsed(result)

        # 빈 문장으로는 검색할 수 없어 형식 오류로 본다
        search_query = plan.search_query.strip()
        if not search_query:
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="빈 검색 문장")

        return QueryPlan(
            in_scope=plan.in_scope,
            search_query=search_query,
            usage=self._to_usage(result["raw"], QUERY_VERSION),
        )

    async def agent_step(
        self,
        question: str,
        history: list[HistoryTurn],
        rounds: list[SearchRound],
        *,
        can_search: bool,
    ) -> AgentStep:
        inputs = build_beta_inputs(question, history, rounds)

        # 검색을 다 썼으면 도구 없이 최종 답만 받는다
        if not can_search:
            result = await self._call(self._answer, inputs)
            draft = _to_answer_draft(_get_parsed(result))

            return AgentStep(draft, self._to_usage(result["raw"], BETA_VERSION))

        # 다시 찾을지 답할지 모델이 고른다
        message: AIMessage = await self._call(self._search_or_answer, inputs)
        _validate_finished(message)

        return AgentStep(_to_action(message), self._to_usage(message, BETA_VERSION))

    async def _call(self, chain: Runnable, inputs: dict[str, Any]) -> Any:
        # 재시도가 곱해지지 않게 여기서만 한다 (모델 자체 재시도는 꺼 둠)
        return await call_with_retry(
            lambda: chain.ainvoke(inputs),
            attempts=self.attempts,
            wait_seconds=self.wait_seconds,
        )

    def _to_usage(self, message: AIMessage, prompt_version: str) -> LlmUsage:
        """응답의 토큰 수로 사용량과 비용을 계산한다."""
        usage = message.usage_metadata or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        cached_tokens = usage.get("input_token_details", {}).get("cache_read", 0)

        # input_tokens에 캐시된 토큰도 들어 있어 빼고 계산한다
        cost_usd = (
            (input_tokens - cached_tokens) * self.pricing.input
            + cached_tokens * self.pricing.cached_input
            + output_tokens * self.pricing.output
        ) / TOKENS_PER_PRICE_UNIT

        metadata = message.response_metadata or {}

        return LlmUsage(
            model=metadata.get("model_name") or self.model_name,
            prompt_version=prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cached_tokens,
            cost_usd=round(cost_usd, 8),
            stop_reason=metadata.get("finish_reason"),
        )


def _validate_finished(message: AIMessage) -> None:
    """길이 제한, 거절 등으로 끊긴 답은 버린다 (SFR-047)."""
    reason = (message.response_metadata or {}).get("finish_reason")
    if reason not in ("stop", "tool_calls"):
        raise AiServerError(ErrorCode.AI_ANSWER_INCOMPLETE, detail=str(reason))


def _get_parsed(result: dict[str, Any]) -> Any:
    """구조화 출력 결과를 꺼낸다 (include_raw=True 형식)."""
    _validate_finished(result["raw"])

    if result.get("parsing_error") or result.get("parsed") is None:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="구조화 출력")

    return result["parsed"]


def _to_action(message: AIMessage) -> AnswerDraft | SearchRequest:
    """도구를 불렀으면 다시 찾기, 아니면 최종 답(JSON)으로 읽는다."""
    if message.invalid_tool_calls:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="도구 인자 형식")

    if message.tool_calls:
        # parallel_tool_calls=False라 도구 호출은 하나만 온다
        query = str(message.tool_calls[0]["args"].get("query", "")).strip()
        if not query:
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="빈 검색 문장")

        return SearchRequest(query)

    try:
        answer = AnswerOutput.model_validate_json(message.text)
    except ValidationError as e:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="최종 답") from e

    return _to_answer_draft(answer)


def _to_answer_draft(output: AnswerOutput) -> AnswerDraft:
    """모델 출력 형식을 그래프가 쓰는 타입으로 바꾼다."""
    return AnswerDraft(
        verdict=Verdict(output.verdict),
        answer=output.answer,
        evidence_keys=output.evidence_ids,
        conflicts=[ConflictDraft(c.value, c.evidence_ids) for c in output.conflicts],
    )
