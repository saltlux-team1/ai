"""베타봇 LLM 호출 (LangChain). 모델을 부르고 결과를 확인하는 일만 한다

프롬프트는 prompts/, 도구는 tools.py, 출력 형식은 outputs.py
"""

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from app.agents.betabot.model import (
    AgentStep,
    AnswerDraft,
    ConflictDraft,
    LlmUsage,
    QueryPlan,
    SearchRequest,
    SearchRound,
)
from app.agents.betabot.outputs import AnswerOutput, QueryPlanOutput
from app.agents.betabot.prompts import (
    BETA_PROMPT,
    BETA_VERSION,
    QUERY_PROMPT,
    QUERY_VERSION,
    beta_inputs,
    query_inputs,
)
from app.agents.betabot.tools import FindEvidence
from app.core.exceptions import AiServerError, ErrorCode
from app.schemas.beta_answer import HistoryTurn, Verdict
from app.shared.retry import call_with_retry


@dataclass(frozen=True)
class Pricing:
    """1M 토큰당 USD. 모르면 0 -> costUsd 도 0"""

    input: float = 0.0
    cached_input: float = 0.0
    output: float = 0.0


class ChatBetaModel:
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

        # 프롬프트 | 모델 체인 3개
        structured = {"method": "json_schema", "strict": True, "include_raw": True}
        # 질문 판정 + 첫 검색 문장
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
        # 검색을 다 썼을 때. 도구 없이 최종 답만
        self._answer = BETA_PROMPT | llm.with_structured_output(
            AnswerOutput, **structured
        )

    # 질문 판정 + 첫 검색 문장
    async def prepare(self, question: str, history: list[HistoryTurn]) -> QueryPlan:
        out = await self._call(self._plan, query_inputs(question, history))
        plan: QueryPlanOutput = _parsed(out)
        if not plan.search_query.strip():
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="빈 검색 문장")
        return QueryPlan(
            in_scope=plan.in_scope,
            search_query=plan.search_query.strip(),
            usage=self._usage(out["raw"], QUERY_VERSION),
        )

    # 다시 찾기 또는 최종 답
    async def agent_step(
        self,
        question: str,
        history: list[HistoryTurn],
        rounds: list[SearchRound],
        *,
        can_search: bool,
    ) -> AgentStep:
        inputs = beta_inputs(question, history, rounds)

        # 검색을 다 썼으면 최종 답만 받는다
        if not can_search:
            out = await self._call(self._answer, inputs)
            return AgentStep(
                _draft(_parsed(out)), self._usage(out["raw"], BETA_VERSION)
            )

        # 1. 모델 호출
        msg: AIMessage = await self._call(self._search_or_answer, inputs)
        _check_finished(msg)
        usage = self._usage(msg, BETA_VERSION)
        # 2. 도구 호출 -> 다시 찾기
        if msg.invalid_tool_calls:
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="도구 인자 형식")
        if msg.tool_calls:
            query = str(msg.tool_calls[0]["args"].get("query", "")).strip()
            if not query:
                raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="빈 검색 문장")
            return AgentStep(SearchRequest(query), usage)
        # 3. 도구 호출이 없으면 최종 답 (JSON)
        try:
            answer = AnswerOutput.model_validate_json(msg.text)
        except ValidationError as e:
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="최종 답") from e
        return AgentStep(_draft(answer), usage)

    # 재시도는 여기서만 (모델 자체 재시도는 꺼 둠)
    async def _call(self, chain: Runnable, inputs: dict) -> Any:
        return await call_with_retry(
            lambda: chain.ainvoke(inputs),
            attempts=self.attempts,
            wait_seconds=self.wait_seconds,
        )

    # 토큰, 비용 -> aiCalls 용
    def _usage(self, msg: AIMessage, prompt_version: str) -> LlmUsage:
        u = msg.usage_metadata or {}
        inp = u.get("input_tokens", 0)
        out = u.get("output_tokens", 0)
        cached = u.get("input_token_details", {}).get("cache_read", 0)
        p = self.pricing
        cost = (
            (inp - cached) * p.input + cached * p.cached_input + out * p.output
        ) / 1e6
        meta = msg.response_metadata or {}
        return LlmUsage(
            model=meta.get("model_name") or self.model_name,
            prompt_version=prompt_version,
            input_tokens=inp,
            output_tokens=out,
            cache_read_tokens=cached,
            cost_usd=round(cost, 8),
            stop_reason=meta.get("finish_reason"),
        )


def _check_finished(msg: AIMessage) -> None:
    """길이 제한, 거절 등으로 끊긴 답은 버린다 (SFR-047)"""
    reason = (msg.response_metadata or {}).get("finish_reason")
    if reason not in ("stop", "tool_calls"):
        raise AiServerError(ErrorCode.AI_ANSWER_INCOMPLETE, detail=str(reason))


def _parsed(out: dict) -> Any:
    """구조화 출력 결과 꺼내기 (include_raw=True 형식)"""
    _check_finished(out["raw"])
    if out.get("parsing_error") or out.get("parsed") is None:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="구조화 출력")
    return out["parsed"]


# 모델 출력 -> 그래프가 쓰는 답 초안
def _draft(a: AnswerOutput) -> AnswerDraft:
    return AnswerDraft(
        verdict=Verdict(a.verdict),
        answer=a.answer,
        evidence_keys=a.evidence_ids,
        conflicts=[ConflictDraft(c.value, c.evidence_ids) for c in a.conflicts],
    )
