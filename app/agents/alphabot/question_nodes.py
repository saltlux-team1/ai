"""문항 하나에 답하는 그래프의 노드. 초안과 보완 질문이 함께 쓴다.

노드는 바뀐 값만 dict로 돌려주고, LangGraph가 그 값을 state에 합친다.
"""

from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from app.agents.alphabot.context import AlphaContext
from app.agents.alphabot.llm import ToolChoice
from app.agents.alphabot.models import EvidenceCandidate, ShownEvidence
from app.agents.alphabot.prompts.messages import (
    ANSWER_CORRECTION,
    ANSWER_VERSION,
    build_answer_messages,
    to_evidence_tag,
)
from app.agents.alphabot.records import CallRecorder, to_tool_call
from app.agents.alphabot.state import QuestionState
from app.agents.alphabot.validators import (
    MAX_SEARCHES,
    parse_answer,
    parse_query_text,
    to_draft_answer,
    validate_search_request,
)
from app.shared.ai_calls import now
from app.shared.evidence_client import EvidenceQuery

MAX_CANDIDATES = 5  # 검색 한 번에 모델에 보여 줄 근거 수

# Spring은 지금 검색어(BM25)로만 찾지만 IAPI-012에서 벡터가 필수라 자리만 채운다
PLACEHOLDER_VECTOR = [1.0] + [0.0] * 3071


async def prepare_question(state: QuestionState) -> dict[str, Any]:
    """지시문과 문항으로 첫 메시지를 만든다."""
    return {"messages": build_answer_messages(state["task"])}


async def answer_question(
    state: QuestionState, runtime: Runtime[AlphaContext]
) -> dict[str, Any]:
    """검색을 요청하거나 최종 답을 낸다."""
    search_count = state["search_count"]
    recorder = _create_recorder(state, runtime.context)
    message = await recorder.run(
        runtime.context.deps.model.answer(
            state["messages"], tool_choice=pick_tool_choice(search_count)
        ),
        ANSWER_VERSION,
    )
    validate_search_request(message, search_count)

    return {"messages": [message], "ai_calls": recorder.ai_calls}


async def find_evidence(
    state: QuestionState, runtime: Runtime[AlphaContext]
) -> dict[str, Any]:
    """모델이 요청한 검색 문장으로 근거를 찾는다 (IAPI-012)."""
    request = state["messages"][-1]
    context = runtime.context
    query = EvidenceQuery(
        company_id=context.company_id,
        handover_id=context.handover_id,
        conversation_id=context.conversation_id,
        query_text=parse_query_text(request),
        query_vector=PLACEHOLDER_VECTOR,
        limit=MAX_CANDIDATES,
    )
    called_at = now()
    candidates = await context.deps.evidence.search(
        query, run_scope=context.run_scope, trace_id=context.trace_id
    )

    refs, content = number_evidence(state["refs"], candidates[:MAX_CANDIDATES])
    tool_call = to_tool_call(
        candidates,
        context,
        call_ref=state["ai_calls"][-1].call_ref,
        limit=MAX_CANDIDATES,
        called_at=called_at,
    )

    return {
        "messages": [ToolMessage(content, tool_call_id=request.tool_calls[0]["id"])],
        "refs": refs,
        "search_count": state["search_count"] + 1,
        "tool_calls": [tool_call],
    }


async def validate_answer(
    state: QuestionState, runtime: Runtime[AlphaContext]
) -> dict[str, Any]:
    """최종 답을 읽고 출처를 검사한다. 형식이 틀리면 한 번만 다시 요청한다."""
    messages = state["messages"]
    recorder = _create_recorder(state, runtime.context)
    added = []
    try:
        output = parse_answer(messages[-1])
    except ValueError:
        correction = HumanMessage(ANSWER_CORRECTION)
        retried = await recorder.run(
            runtime.context.deps.model.answer(
                [*messages, correction], tool_choice=ToolChoice.NONE
            ),
            ANSWER_VERSION,
        )
        if retried.tool_calls:
            raise ValueError("형식 재시도에서 검색 도구를 요청했습니다") from None
        output = parse_answer(retried)
        added = [correction, retried]

    return {
        "messages": added,
        "output": output,
        "result": to_draft_answer(state["task"], state["refs"], output),
        "ai_calls": recorder.ai_calls,
    }


def pick_tool_choice(search_count: int) -> ToolChoice:
    """첫 호출은 반드시 검색하게 하고, 횟수를 다 쓰면 검색을 막는다."""
    if search_count == 0:
        return ToolChoice.REQUIRED
    if search_count >= MAX_SEARCHES:
        return ToolChoice.NONE

    return ToolChoice.AUTO


def number_evidence(
    refs: dict[str, ShownEvidence], candidates: list[EvidenceCandidate]
) -> tuple[dict[str, ShownEvidence], str]:
    """근거에 E번호를 매기고 모델이 읽을 글로 바꾼다. 앞에서 나온 근거는 번호를 다시 쓴다."""
    numbered = dict(refs)
    aliases = {shown: alias for alias, shown in refs.items()}
    tags: list[str] = []
    for candidate in candidates:
        shown = ShownEvidence(candidate.kind, candidate.id)
        if shown not in aliases:
            aliases[shown] = f"E{len(numbered) + 1}"
            numbered[aliases[shown]] = shown
        tags.append(to_evidence_tag(aliases[shown], candidate))

    return numbered, "\n".join(tags) if tags else "근거 없음"


def _create_recorder(state: QuestionState, context: AlphaContext) -> CallRecorder:
    return CallRecorder(
        context, owner=state["task"].task_id, previous_count=len(state["ai_calls"])
    )
