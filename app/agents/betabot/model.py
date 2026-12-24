"""베타봇이 LLM 에게 묻는 것 (인터페이스 + 가짜 구현)

1. prepare: 업무 질문인지 판정 + 앞 대화를 반영한 첫 검색 문장
2. agent_step: 검색 결과를 보고 답하거나, 검색 문장을 바꿔 다시 찾기
   can_search=False 면 무조건 답한다

실제 구현은 chat_model.py
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from app.schemas.beta_answer import HistoryTurn, Verdict
from app.shared.evidence_client import Candidate


@dataclass(frozen=True)
class LlmUsage:
    model: str
    prompt_version: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    first_token_ms: int | None = None
    stop_reason: str | None = None


@dataclass(frozen=True)
class QueryPlan:
    in_scope: bool  # 이 인수인계 업무에 대한 질문인지
    search_query: str  # history를 반영한 독립 검색 문장 (첫 검색에 씀)
    usage: LlmUsage


class SearchOutcome(StrEnum):
    FOUND = "found"  # 기준 이상 근거가 있음
    EMPTY = "empty"  # 후보 0건
    BELOW_THRESHOLD = "below_threshold"  # 후보는 있으나 리랭크 기준 점수 미만


@dataclass(frozen=True)
class SearchRound:
    """find_evidence 한 번의 결과. 에이전트가 다음 행동을 정할 때 본다."""

    query: str
    outcome: SearchOutcome
    evidence: list[Candidate]  # 기준 이상만 (FOUND가 아니면 빈 목록)


@dataclass(frozen=True)
class ConflictDraft:
    value: str
    evidence_keys: list[str]  # 예: ["chunk:7001"]


@dataclass(frozen=True)
class AnswerDraft:
    verdict: Verdict
    answer: str | None
    evidence_keys: list[str]  # 예: ["chunk:7002"]
    conflicts: list[ConflictDraft] = field(default_factory=list)


@dataclass(frozen=True)
class SearchRequest:
    """다시 찾기 (find_evidence 도구 호출)"""

    query: str


@dataclass(frozen=True)
class AgentStep:
    action: AnswerDraft | SearchRequest
    usage: LlmUsage


class BetaModel(Protocol):
    async def prepare(self, question: str, history: list[HistoryTurn]) -> QueryPlan: ...

    async def agent_step(
        self,
        question: str,
        history: list[HistoryTurn],
        rounds: list[SearchRound],
        *,
        can_search: bool,
    ) -> AgentStep: ...


class FakeBetaModel:
    """키 없이 개발, 테스트용

    항상 업무 질문으로 본다. 근거 있음 -> 점수 제일 높은 근거로 답
    근거 없음 -> 검색할 수 있으면 같은 질문으로 다시 찾기, 아니면 모름
    """

    model = "fake-llm"

    async def prepare(self, question: str, history: list[HistoryTurn]) -> QueryPlan:
        return QueryPlan(
            in_scope=True,
            search_query=question,
            usage=LlmUsage(model=self.model, prompt_version="query-fake"),
        )

    async def agent_step(
        self,
        question: str,
        history: list[HistoryTurn],
        rounds: list[SearchRound],
        *,
        can_search: bool,
    ) -> AgentStep:
        usage = LlmUsage(model=self.model, prompt_version="beta-fake")
        pool = [c for r in rounds for c in r.evidence]
        if pool:
            top = max(pool, key=lambda c: c.score)
            draft = AnswerDraft(Verdict.ANSWERED, top.text, [top.ref_key])
            return AgentStep(draft, usage)
        if can_search:
            return AgentStep(SearchRequest(question), usage)
        return AgentStep(AnswerDraft(Verdict.UNKNOWN, None, []), usage)
