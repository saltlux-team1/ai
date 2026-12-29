"""AI 호출과 검색 기록: 번호, 검색과의 연결, 토큰과 비용."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.alphabot.context import AlphaDeps
from app.agents.alphabot.draft_graph import draft_graph
from app.agents.alphabot.fakes import (
    FakeAlphaModel,
    FakeEvidenceSearcher,
    create_search_message,
    to_json_message,
)
from app.agents.alphabot.followup_graph import followup_graph
from app.agents.alphabot.models import Pricing, TaskMode, WrittenItem
from app.agents.alphabot.records import CallRecorder
from app.agents.alphabot.state import create_draft_state, create_followup_state
from tests.alphabot_helpers import (
    ANSWER,
    make_candidate,
    make_context,
    make_task,
    run_graph,
)


class ClumsyModel(FakeAlphaModel):
    """문항마다 두 번 검색하고, 형식이 있는 답은 모두 한 번씩 틀린다."""

    def __init__(self, answer: dict | None = None) -> None:
        self.final_answer = answer or ANSWER

    async def answer(self, messages, *, tool_choice) -> AIMessage:
        # 문항끼리 섞여 실행되게 순서를 양보한다
        await asyncio.sleep(0)
        searches = sum(isinstance(message, ToolMessage) for message in messages)
        if searches < 2:
            return create_search_message(f"검색 {searches + 1}")
        if not is_correction(messages):
            return AIMessage("이건 JSON이 아님")

        return to_json_message(self.final_answer)

    async def select_related(self, messages) -> AIMessage:
        if not is_correction(messages):
            return AIMessage("이건 JSON이 아님")

        return await super().select_related(messages[:-2])

    async def write_question(self, messages) -> AIMessage:
        if not is_correction(messages):
            return AIMessage("이건 JSON이 아님")

        return await super().write_question(messages[:-2])


def is_correction(messages) -> bool:
    last = messages[-1]

    return isinstance(last, HumanMessage) and last.content.startswith("직전 답변은")


def get_refs(calls) -> list[str]:
    return [call.call_ref for call in calls]


def test_초안은_재요청까지_기록하고_문항끼리_번호가_겹치지_않음():
    tasks = [make_task("1"), make_task("2"), make_task("3")]
    context = make_context(ClumsyModel(), FakeEvidenceSearcher([make_candidate()]))

    final = run_graph(draft_graph, create_draft_state(tasks), context)

    # 문항마다 검색 요청 2번 + 틀린 답 1번 + 다시 받은 답 1번
    refs = get_refs(final["ai_calls"])
    assert refs == [f"{task}-c{number}" for task in "123" for number in range(1, 5)]
    assert len(refs) == len(set(refs))
    # 검색 기록은 그 검색을 요청한 AI 호출을 가리킨다
    assert get_refs(final["tool_calls"]) == [
        f"{task}-c{number}" for task in "123" for number in (1, 2)
    ]


def test_보완_질문은_항목_고르기와_질문_만들기도_기록함():
    tasks = [make_task("1", mode=TaskMode.FILL_OR_ASK)]
    items = [WrittenItem("9", "90", "정산 순서", "월말에 정산합니다.")]
    context = make_context(ClumsyModel(), FakeEvidenceSearcher([make_candidate()]))

    final = run_graph(
        followup_graph, create_followup_state(tasks, "사유", items), context
    )

    calls = [(call.call_ref, call.prompt_version) for call in final["ai_calls"]]
    assert calls == [
        ("select-c1", "select-1"),
        ("select-c2", "select-1"),
        *[(f"1-c{number}", "answer-1") for number in range(1, 5)],
        *[(f"9-c{number}", "answer-1") for number in range(1, 5)],
        ("9-c5", "question-1"),
        ("9-c6", "question-1"),
    ]


def test_충돌로_결과에서_뺀_항목도_호출은_기록함():
    conflict = {"status": "충돌", "evidence": [], "answer": "", "usedRefs": []}
    tasks = [make_task("1", mode=TaskMode.FILL_OR_ASK)]
    context = make_context(ClumsyModel(conflict), FakeEvidenceSearcher())

    final = run_graph(followup_graph, create_followup_state(tasks, None, []), context)

    assert final["omitted_ids"] == ["1"]
    assert len(final["ai_calls"]) == 4
    assert len(final["tool_calls"]) == 2


@pytest.mark.parametrize(
    ("candidates", "target_id"),
    [([make_candidate("7002"), make_candidate("7003")], "chunk:7002"), ([], None)],
)
def test_검색_기록에는_첫_근거의_ID만_남고_검색_문장은_없음(candidates, target_id):
    context = make_context(evidence=FakeEvidenceSearcher(candidates))

    final = run_graph(draft_graph, create_draft_state([make_task()]), context)

    tool_call = final["tool_calls"][0]
    assert tool_call.target_id == target_id
    assert tool_call.tool_name == "find_evidence"
    assert tool_call.conversation_id == "run-test-501-trace-1"
    assert tool_call.arguments == {"limit": 5}


def record(message: AIMessage, **deps):
    async def reply() -> AIMessage:
        return message

    context = make_context()
    context = type(context)(
        **{
            **vars(context),
            "deps": AlphaDeps(FakeAlphaModel(), FakeEvidenceSearcher(), **deps),
        }
    )
    recorder = CallRecorder(context, owner="1")
    asyncio.run(recorder.run(reply(), "answer-1"))

    return recorder.ai_calls[0]


def test_토큰과_비용은_캐시된_토큰을_따로_계산함():
    message = AIMessage(
        "답",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 200,
            "total_tokens": 1200,
            "input_token_details": {"cache_read": 400},
        },
        response_metadata={"model_name": "실제-모델", "status": "completed"},
    )

    call = record(message, pricing=Pricing(input=2.0, cached_input=0.5, output=8.0))

    assert (call.input_tokens, call.output_tokens) == (1000, 200)
    assert call.cache_read_tokens == 400
    # (600 * 2.0 + 400 * 0.5 + 200 * 8.0) / 1,000,000
    assert call.cost_usd == 0.003
    assert call.model == "실제-모델"
    assert call.stop_reason == "completed"


def test_사용량이_없는_응답은_0과_설정한_모델_이름으로_기록함():
    call = record(AIMessage("답"), model_name="설정-모델")

    assert (call.input_tokens, call.output_tokens, call.cost_usd) == (0, 0, 0.0)
    assert call.model == "설정-모델"
    assert call.stop_reason is None
