"""베타봇 그래프의 노드 함수와 노드가 쓰는 판단, 검증, 기록 함수.

노드는 바뀐 값만 dict로 돌려주고, LangGraph가 그 값을 state에 합친다.
rounds, ai_calls, tool_calls는 덮어쓰지 않고 뒤에 덧붙는다 (state.py).
"""

from typing import Any

from langgraph.runtime import Runtime

from app.agents.betabot.context import BetaContext
from app.agents.betabot.models import (
    AnswerDraft,
    ConflictDraft,
    LlmUsage,
    SearchOutcome,
    SearchRound,
)
from app.agents.betabot.state import BetaState
from app.agents.betabot.tools import FIND_EVIDENCE
from app.schemas.beta_answer import Conflict, Verdict
from app.schemas.common import AiCall, EvidenceRef, ToolCall
from app.shared.ai_calls import Stopwatch, ai_call, now
from app.shared.embedding import EmbeddingResult
from app.shared.evidence_client import Candidate, EvidenceQuery

# ====================================
# 노드
# ====================================


async def prepare_query(
    state: BetaState, runtime: Runtime[BetaContext]
) -> dict[str, Any]:
    """업무 질문인지 판정하고 첫 검색 문장을 만든다."""
    watch = Stopwatch()
    plan = await runtime.context.deps.model.prepare(state["question"], state["history"])

    call_ref = _build_call_ref(state)
    call = _to_ai_call(
        plan.usage,
        call_ref=call_ref,
        purpose="beta_query",
        trace_id=state["trace_id"],
        watch=watch,
    )
    update: dict[str, Any] = {"in_scope": plan.in_scope, "ai_calls": [call]}

    # 업무 밖이면 검색 없이 끝난다
    if not plan.in_scope:
        return update | {"verdict": Verdict.OUT_OF_SCOPE}

    # 검색 기록이 이 호출을 가리키도록 번호도 함께 넘긴다
    return update | {"pending_query": plan.search_query, "pending_call_ref": call_ref}


async def find_evidence(
    state: BetaState, runtime: Runtime[BetaContext]
) -> dict[str, Any]:
    """임베딩, 근거 찾기(IAPI-012), 리랭크, 기준 점수 거르기를 차례로 한다."""
    query = state["pending_query"]
    settings = runtime.context.deps.settings

    # Spring은 지금 BM25로만 찾지만 IAPI-012에서 벡터가 필수라 만들어 보낸다
    embedded, embedding_call = await _embed_query(query, state, runtime.context)
    ai_calls = [embedding_call]

    called_at = now()
    candidates = await _search_candidates(
        query, embedded.vector, state, runtime.context
    )

    # 후보가 없으면 리랭커를 부르지 않는다
    kept: list[Candidate] = []
    if candidates:
        reranked, rerank_call = await _rerank_candidates(
            query, candidates, state, runtime.context
        )
        ai_calls.append(rerank_call)
        kept = filter_by_score(reranked, settings.rerank_min_score)

    # Spring이 저장할 도구 호출 기록
    tool_call = ToolCall(
        call_ref=state["pending_call_ref"],  # 이 검색을 요청한 AI 호출
        conversation_id=state["conversation_id"],
        tool_name=FIND_EVIDENCE,
        target_id=kept[0].ref_key if kept else None,
        arguments={"limit": settings.retrieve_limit},
        result="success",
        called_at=called_at,
    )
    search_round = SearchRound(
        query=query, outcome=judge_outcome(candidates, kept), evidence=kept
    )

    return {
        "rounds": [search_round],
        "pending_query": None,  # 비워 두지 않으면 agent 다음에 또 검색한다
        "ai_calls": ai_calls,
        "tool_calls": [tool_call],
    }


async def agent(state: BetaState, runtime: Runtime[BetaContext]) -> dict[str, Any]:
    """검색 결과를 보고 답하거나, 검색 문장을 바꿔 다시 찾는다."""
    deps = runtime.context.deps
    # 첫 검색도 횟수에 들어간다
    can_search = len(state["rounds"]) < deps.settings.max_searches

    watch = Stopwatch()
    step = await deps.model.agent_step(
        state["question"], state["history"], state["rounds"], can_search=can_search
    )

    call_ref = _build_call_ref(state)
    call = _to_ai_call(
        step.usage,
        call_ref=call_ref,
        purpose="beta_answer",
        trace_id=state["trace_id"],
        watch=watch,
    )
    update: dict[str, Any] = {"ai_calls": [call]}

    if isinstance(step.action, AnswerDraft):
        return update | _to_draft_update(step.action)

    # 검색을 다 썼는데도 도구를 부르면 모름으로 끝낸다 (무한 반복 방지)
    if not can_search:
        return update | _to_draft_update(AnswerDraft(Verdict.UNKNOWN, None, []))

    return update | {"pending_query": step.action.query, "pending_call_ref": call_ref}


async def validate_output(state: BetaState) -> dict[str, Any]:
    """모델이 낸 근거 ID와 판정을 다시 검사한다."""
    # 이번 실행에서 실제로 받은 근거만 인정한다
    allowed = {c.ref_key: c.evidence for r in state["rounds"] for c in r.evidence}
    evidence = pick_allowed_evidence(state["draft_evidence_keys"], allowed)
    conflicts = pick_valid_conflicts(state["draft_conflicts"], allowed)

    # 답했다는데 근거나 답이 비었으면 모름으로 바꾼다
    verdict = state["verdict"]
    answer = state["answer"]
    has_answer = bool(answer and answer.strip())
    if verdict == Verdict.ANSWERED and not (evidence and has_answer):
        verdict = Verdict.UNKNOWN

    # 답하지 않았으면 모델이 남긴 답과 근거를 내보내지 않는다
    if verdict != Verdict.ANSWERED:
        answer, evidence, conflicts = None, [], []

    return {
        "verdict": verdict,
        "answer": answer,
        "evidence": evidence,
        "conflicts": conflicts,
    }


async def build_response(state: BetaState) -> dict[str, Any]:
    """모름과 업무 밖은 답을 비운다. 안내 문구는 화면이 보여 준다 (ANS-001)."""
    if state["verdict"] == Verdict.ANSWERED:
        return {}

    return {"answer": None, "evidence": [], "conflicts": []}


# ====================================
# 근거 찾기 단계
# ====================================


async def _embed_query(
    query: str, state: BetaState, context: BetaContext
) -> tuple[EmbeddingResult, AiCall]:
    """검색 문장을 벡터로 바꾸고 호출 기록을 함께 돌려준다."""
    watch = Stopwatch()
    embedded = await context.deps.embedder.embed(query)

    call = ai_call(
        call_ref=_build_call_ref(state),
        purpose="embedding",
        model=embedded.model,
        trace_id=state["trace_id"],
        watch=watch,
        input_tokens=embedded.input_tokens,
    )

    return embedded, call


async def _search_candidates(
    query: str, vector: list[float], state: BetaState, context: BetaContext
) -> list[Candidate]:
    """Spring에 근거 찾기를 요청한다 (IAPI-012)."""
    evidence_query = EvidenceQuery(
        company_id=state["company_id"],
        handover_id=state["handover_id"],
        conversation_id=state["conversation_id"],
        query_text=query,
        query_vector=vector,
        limit=context.deps.settings.retrieve_limit,
    )

    return await context.deps.evidence.search(
        evidence_query, run_scope=context.run_scope, trace_id=state["trace_id"]
    )


async def _rerank_candidates(
    query: str, candidates: list[Candidate], state: BetaState, context: BetaContext
) -> tuple[list[Candidate], AiCall]:
    """후보를 관련도순으로 정렬해 상위 rerank_top_k개만 남긴다."""
    watch = Stopwatch()
    reranked = await context.deps.reranker.rerank(
        query, candidates, context.deps.settings.rerank_top_k
    )

    call = ai_call(
        # 같은 노드의 임베딩 호출이 아직 state에 없어 번호를 하나 건너뛴다
        call_ref=_build_call_ref(state, offset=1),
        purpose="rerank",
        model=reranked.model,
        trace_id=state["trace_id"],
        watch=watch,
        input_tokens=reranked.input_tokens,
    )

    return reranked.candidates, call


# ====================================
# 판단, 검증
# ====================================


def filter_by_score(
    candidates: list[Candidate], min_score: float | None
) -> list[Candidate]:
    """기준 점수 미만을 버린다. 기준이 없으면 그대로 둔다."""
    if min_score is None:
        return candidates

    return [c for c in candidates if c.score >= min_score]


def judge_outcome(candidates: list[Candidate], kept: list[Candidate]) -> SearchOutcome:
    """에이전트가 검색 문장을 어떻게 바꿀지 정하도록 못 찾은 이유를 구분한다."""
    if kept:
        return SearchOutcome.FOUND
    if candidates:
        return SearchOutcome.BELOW_THRESHOLD

    return SearchOutcome.EMPTY


def pick_allowed_evidence(
    keys: list[str], allowed: dict[str, EvidenceRef]
) -> list[EvidenceRef]:
    """이번 검색에서 받은 근거만 중복 없이 고른다. 모델이 지어낸 ID는 버린다."""
    picked: list[EvidenceRef] = []
    for key in keys:
        if key in allowed and allowed[key] not in picked:
            picked.append(allowed[key])

    return picked


def pick_valid_conflicts(
    drafts: list[ConflictDraft], allowed: dict[str, EvidenceRef]
) -> list[Conflict]:
    """값이 있고 확인된 근거가 남은 것만 고른다."""
    conflicts = [
        Conflict(
            value=draft.value,
            evidence=pick_allowed_evidence(draft.evidence_keys, allowed),
        )
        for draft in drafts
    ]

    return [c for c in conflicts if c.evidence and c.value.strip()]


# ====================================
# 기록, 변환
# ====================================


def _build_call_ref(state: BetaState, offset: int = 0) -> str:
    """aiCalls의 callRef 번호 (c1, c2, ...)."""
    return f"c{len(state['ai_calls']) + 1 + offset}"


def _to_ai_call(
    usage: LlmUsage, *, call_ref: str, purpose: str, trace_id: str, watch: Stopwatch
) -> AiCall:
    """LLM 사용량을 aiCalls 기록 하나로 바꾼다. 걸린 시간은 이때 잰다."""
    return ai_call(
        call_ref=call_ref,
        purpose=purpose,
        model=usage.model,
        prompt_version=usage.prompt_version,
        trace_id=trace_id,
        watch=watch,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        cost_usd=usage.cost_usd,
        first_token_ms=usage.first_token_ms,
        stop_reason=usage.stop_reason,
    )


def _to_draft_update(draft: AnswerDraft) -> dict[str, Any]:
    """답 초안을 state에 넣을 값으로 바꾼다. 검증은 validate_output이 한다."""
    return {
        "verdict": draft.verdict,
        "answer": draft.answer,
        "draft_evidence_keys": draft.evidence_keys,
        "draft_conflicts": draft.conflicts,
    }
