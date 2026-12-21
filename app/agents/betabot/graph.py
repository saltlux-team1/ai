"""베타봇 그래프 (IAPI-007). 근거 찾기를 도구로 쓰는 에이전트

START -> prepare_query -> find_evidence <-> agent -> validate_output -> build_response -> END
업무 밖 질문이면 prepare_query -> build_response 로 바로 끝난다.

근거 찾기는 최대 max_searches 회 (첫 검색 포함). 다 쓰면 agent 는 무조건 답한다.
"""

from dataclasses import dataclass

from langgraph.graph import END, START, StateGraph

from app.agents.betabot.model import (
    AnswerDraft,
    BetaModel,
    LlmUsage,
    SearchOutcome,
    SearchRound,
)
from app.agents.betabot.state import BetaState
from app.schemas.beta_answer import Conflict, Verdict
from app.schemas.common import AiCall, EvidenceRef, ToolCall
from app.shared.ai_calls import Stopwatch, ai_call, now
from app.shared.embedding import Embedder
from app.shared.evidence_client import EvidenceClient, EvidenceQuery
from app.shared.reranker import Reranker


# 베타봇 설정값 (.env 의 BETA_*)
@dataclass(frozen=True)
class BetaSettings:
    retrieve_limit: int = 20  # IAPI-012에 요청할 후보 수
    rerank_top_k: int = 8  # 답 생성에 넘길 근거 수
    rerank_min_score: float | None = None  # 이 점수 미만은 버림. 없으면 검사 안 함
    max_searches: int = 2  # 한 질문에 find_evidence 최대 횟수 (첫 검색 포함)


# 그래프가 쓰는 외부 클라이언트. 테스트에서는 가짜로 바꿔 끼운다
@dataclass(frozen=True)
class BetaDeps:
    model: BetaModel
    embedder: Embedder
    evidence: EvidenceClient
    reranker: Reranker
    settings: BetaSettings = BetaSettings()


# aiCalls 의 callRef 번호 (c1, c2, ...)
def _next_ref(state: BetaState, offset: int = 0) -> str:
    return f"c{len(state.get('ai_calls', [])) + 1 + offset}"


# LLM 사용량 -> aiCalls 한 줄
def _llm_call(
    call_ref: str, purpose: str, u: LlmUsage, trace_id: str, watch: Stopwatch
) -> AiCall:
    return ai_call(
        call_ref=call_ref,
        purpose=purpose,
        model=u.model,
        prompt_version=u.prompt_version,
        trace_id=trace_id,
        watch=watch,
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_read_tokens=u.cache_read_tokens,
        cache_write_tokens=u.cache_write_tokens,
        cost_usd=u.cost_usd,
        first_token_ms=u.first_token_ms,
        stop_reason=u.stop_reason,
    )


def build_beta_graph(deps: BetaDeps, *, run_scope: str):
    # 요청마다 만든다. run_scope 는 state 에 넣지 않고 여기서만 쓴다 (로그, 모델 입력에 안 남게)
    settings = deps.settings

    # 질문 판정 + 첫 검색 문장 만들기
    async def prepare_query(state: BetaState) -> dict:
        watch = Stopwatch()
        plan = await deps.model.prepare(state["question"], state["history"])
        ref = _next_ref(state)
        update: dict = {
            "in_scope": plan.in_scope,
            "ai_calls": [
                _llm_call(ref, "beta_query", plan.usage, state["trace_id"], watch)
            ],
        }
        # 업무 질문이면 바로 검색, 아니면 업무 밖으로 끝낸다
        if plan.in_scope:
            update["pending_query"] = plan.search_query
            update["pending_call_ref"] = ref
        else:
            update["verdict"] = Verdict.OUT_OF_SCOPE
        return update

    # 근거 찾기 도구. 임베딩 -> IAPI-012 -> 리랭크 -> 기준 점수 거르기
    async def find_evidence(state: BetaState) -> dict:
        query = state["pending_query"]
        trace_id = state["trace_id"]
        calls: list[AiCall] = []

        # 1. 검색 문장 임베딩
        watch = Stopwatch()
        embedded = await deps.embedder.embed(query)
        calls.append(
            ai_call(
                call_ref=_next_ref(state, len(calls)),
                purpose="embedding",
                model=embedded.model,
                trace_id=trace_id,
                watch=watch,
                input_tokens=embedded.input_tokens,
            )
        )

        # 2. Spring 에 근거 찾기 요청 (IAPI-012)
        called_at = now()
        candidates = await deps.evidence.search(
            EvidenceQuery(
                company_id=state["company_id"],
                handover_id=state["handover_id"],
                conversation_id=state["conversation_id"],
                query_text=query,
                query_vector=embedded.vector,
                limit=settings.retrieve_limit,
            ),
            run_scope=run_scope,
            trace_id=trace_id,
        )

        # 3. 리랭크. 후보가 없으면 건너뛴다
        kept = []
        if candidates:
            watch = Stopwatch()
            reranked = await deps.reranker.rerank(
                query, candidates, settings.rerank_top_k
            )
            calls.append(
                ai_call(
                    call_ref=_next_ref(state, len(calls)),
                    purpose="rerank",
                    model=reranked.model,
                    trace_id=trace_id,
                    watch=watch,
                    input_tokens=reranked.input_tokens,
                )
            )
            kept = reranked.candidates
            if settings.rerank_min_score is not None:
                kept = [c for c in kept if c.score >= settings.rerank_min_score]

        # 4. 결과 판정. agent 가 다시 찾을지 정할 때 본다
        if kept:
            outcome = SearchOutcome.FOUND
        elif candidates:
            outcome = SearchOutcome.BELOW_THRESHOLD
        else:
            outcome = SearchOutcome.EMPTY

        # 5. toolCalls 기록
        tool = ToolCall(
            call_ref=state["pending_call_ref"],  # 이 검색을 요청한 AI 호출
            conversation_id=state["conversation_id"],
            tool_name="find_evidence",
            target_id=kept[0].ref_key if kept else None,
            arguments={"limit": settings.retrieve_limit},
            result="success",
            called_at=called_at,
        )
        return {
            "rounds": [SearchRound(query=query, outcome=outcome, evidence=kept)],
            "pending_query": None,
            "ai_calls": calls,
            "tool_calls": [tool],
        }

    # 검색 결과를 보고 답하거나, 검색 문장을 바꿔 다시 찾는다
    async def agent(state: BetaState) -> dict:
        can_search = len(state["rounds"]) < settings.max_searches
        watch = Stopwatch()
        step = await deps.model.agent_step(
            state["question"], state["history"], state["rounds"], can_search=can_search
        )
        ref = _next_ref(state)
        update: dict = {
            "ai_calls": [
                _llm_call(ref, "beta_answer", step.usage, state["trace_id"], watch)
            ]
        }
        action = step.action
        if isinstance(action, AnswerDraft) or not can_search:
            # 검색을 다 썼는데도 도구를 부르면 모름으로 끝낸다
            draft = action if isinstance(action, AnswerDraft) else None
            update.update(
                verdict=draft.verdict if draft else Verdict.UNKNOWN,
                answer=draft.answer if draft else None,
                draft_evidence_keys=draft.evidence_keys if draft else [],
                draft_conflicts=draft.conflicts if draft else [],
            )
        else:
            update.update(pending_query=action.query, pending_call_ref=ref)
        return update

    # 모델 출력 검증
    async def validate_output(state: BetaState) -> dict:
        # 1. 근거 ID 는 이번 검색에서 받은 것만 인정 (모델이 지어낸 ID 는 버림)
        allowed = {
            c.ref_key: c.evidence for r in state.get("rounds", []) for c in r.evidence
        }

        def refs(keys: list[str]) -> list[EvidenceRef]:
            picked: list[EvidenceRef] = []
            for k in keys:
                if k in allowed and allowed[k] not in picked:
                    picked.append(allowed[k])
            return picked

        evidence = refs(state.get("draft_evidence_keys", []))
        conflicts = [
            Conflict(value=c.value, evidence=refs(c.evidence_keys))
            for c in state.get("draft_conflicts", [])
        ]
        conflicts = [c for c in conflicts if c.evidence and c.value.strip()]

        # 2. 답했다는데 근거나 답이 비었으면 모름으로 바꾼다
        verdict = state["verdict"]
        answer = state.get("answer")
        if verdict == Verdict.ANSWERED and (not evidence or not (answer or "").strip()):
            verdict = Verdict.UNKNOWN
        # 3. 모름, 업무 밖은 답, 근거를 비운다
        if verdict != Verdict.ANSWERED:
            answer, evidence, conflicts = None, [], []

        return {
            "verdict": verdict,
            "answer": answer,
            "evidence": evidence,
            "conflicts": conflicts,
        }

    # 응답 정리. 모름, 업무 밖 문구는 화면이 보여 준다 (ANS-001)
    async def build_response(state: BetaState) -> dict:
        if state["verdict"] != Verdict.ANSWERED:
            return {"answer": None, "evidence": [], "conflicts": []}
        return {}

    # 분기
    def after_prepare(state: BetaState) -> str:
        return "find_evidence" if state["in_scope"] else "build_response"

    def after_agent(state: BetaState) -> str:
        return "find_evidence" if state.get("pending_query") else "validate_output"

    # 그래프 조립
    g = StateGraph(BetaState)
    g.add_node("prepare_query", prepare_query)
    g.add_node("find_evidence", find_evidence)
    g.add_node("agent", agent)
    g.add_node("validate_output", validate_output)
    g.add_node("build_response", build_response)

    g.add_edge(START, "prepare_query")
    g.add_conditional_edges("prepare_query", after_prepare)
    g.add_edge("find_evidence", "agent")
    g.add_conditional_edges("agent", after_agent)
    g.add_edge("validate_output", "build_response")
    g.add_edge("build_response", END)
    return g.compile()
