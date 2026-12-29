"""베타봇 내부 데이터 타입."""

from dataclasses import dataclass, field
from enum import StrEnum

from app.schemas.beta_answer import Verdict
from app.shared.evidence_client import Candidate


@dataclass(frozen=True)
class LlmUsage:
    """LLM 호출 한 번의 사용량. aiCalls 기록에 쓴다."""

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
    """질문 판정과 첫 검색 문장 (prepare 결과)."""

    in_scope: bool  # 이 인수인계 업무에 대한 질문인지
    search_query: str  # history를 반영한 독립 검색 문장 (첫 검색에 씀)
    usage: LlmUsage


class SearchOutcome(StrEnum):
    """검색 결과. 못 찾은 이유에 따라 모델이 검색 문장을 다르게 바꾼다."""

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
    """답과 다른 값과 그 근거. 근거 ID는 아직 검증하지 않았다."""

    value: str
    evidence_keys: list[str]  # 예: ["chunk:7001"]


@dataclass(frozen=True)
class AnswerDraft:
    """LLM이 낸 답. 근거 ID는 아직 검증하지 않았다."""

    verdict: Verdict
    answer: str | None
    evidence_keys: list[str]  # 예: ["chunk:7002"]
    conflicts: list[ConflictDraft] = field(default_factory=list)


@dataclass(frozen=True)
class SearchRequest:
    """다시 찾기 (find_evidence 도구 호출)."""

    query: str


@dataclass(frozen=True)
class AgentStep:
    """에이전트가 고른 다음 행동 하나: 답하기 또는 다시 찾기."""

    action: AnswerDraft | SearchRequest
    usage: LlmUsage
