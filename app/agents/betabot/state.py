"""베타봇 그래프 state.

X-Run-Scope 토큰은 모델 입력과 로그에 남지 않게 여기가 아니라 context.py에 둔다.
"""

import operator
from typing import Annotated, TypedDict

from app.agents.betabot.models import ConflictDraft, SearchRound
from app.schemas.beta_answer import Conflict, HistoryTurn, Verdict
from app.schemas.common import AiCall, EvidenceRef, ToolCall


class BetaState(TypedDict, total=False):
    # 요청
    company_id: str
    handover_id: str
    conversation_id: str
    trace_id: str
    question: str
    history: list[HistoryTurn]  # 길이 한도 안으로 줄인 것

    # 중간 결과
    in_scope: bool
    pending_query: str | None  # 다음 find_evidence에 쓸 검색 문장
    pending_call_ref: str  # 그 검색을 요청한 AI 호출 (toolCalls.callRef)
    rounds: Annotated[list[SearchRound], operator.add]  # 검색마다 덧붙임
    draft_evidence_keys: list[str]  # LLM이 고른 근거 (검증 전), 예: chunk:7002
    draft_conflicts: list[ConflictDraft]  # LLM이 고른 다른 값 (검증 전)

    # 응답
    verdict: Verdict
    answer: str | None
    evidence: list[EvidenceRef]
    conflicts: list[Conflict]

    # 기록 (노드마다 덧붙임)
    ai_calls: Annotated[list[AiCall], operator.add]
    tool_calls: Annotated[list[ToolCall], operator.add]
