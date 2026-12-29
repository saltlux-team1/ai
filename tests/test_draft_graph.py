"""초안 그래프: 문항 나누기, 요청 순서, 결과 검사."""

import dataclasses

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from app.agents.alphabot.draft_graph import draft_graph
from app.agents.alphabot.fakes import (
    FakeAlphaModel,
    create_search_message,
    to_json_message,
)
from app.agents.alphabot.models import DraftAnswer
from app.agents.alphabot.state import create_draft_state
from tests.alphabot_helpers import (
    ANSWER,
    make_candidate,
    make_context,
    make_task,
    run_graph,
)


class StubQuestionGraph:
    """문항 그래프 자리에 넣어 문항마다 정해진 답을 돌려준다."""

    def __init__(self, **changes) -> None:
        self.seen_ids: list[str] = []
        self.changes = changes

    async def ainvoke(self, state, *, context):
        assert state["messages"] == []
        assert state["refs"] == {}
        assert state["search_count"] == 0
        question_id = state["task"].question_id
        self.seen_ids.append(question_id)
        answer = DraftAnswer(question_id, f"답 {question_id}", [f"chunk-{question_id}"])

        return {
            "result": dataclasses.replace(answer, **self.changes),
            "ai_calls": [],
            "tool_calls": [],
        }


@pytest.fixture
def use_stub(monkeypatch):
    def replace_question_graph(**changes) -> StubQuestionGraph:
        stub = StubQuestionGraph(**changes)
        monkeypatch.setattr("app.agents.alphabot.draft_nodes.question_graph", stub)

        return stub

    return replace_question_graph


def make_tasks(*question_ids: str):
    return [make_task(i, name=f"문항 {i}") for i in question_ids]


def test_문항마다_실행하고_요청_순서로_돌려줌(use_stub):
    stub = use_stub()

    final = run_graph(draft_graph, create_draft_state(make_tasks("q-3", "q-1", "q-2")))

    assert set(stub.seen_ids) == {"q-1", "q-2", "q-3"}
    assert [answer.question_id for answer in final["answers"]] == ["q-3", "q-1", "q-2"]
    assert [answer.source_chunk_ids for answer in final["answers"]] == [
        ["chunk-q-3"],
        ["chunk-q-1"],
        ["chunk-q-2"],
    ]


def test_문항이_없으면_모델을_부르지_않음(use_stub):
    stub = use_stub()

    final = run_graph(draft_graph, create_draft_state([]))

    assert final["answers"] == []
    assert stub.seen_ids == []


def test_문항_ID가_겹치면_실행_전에_오류(use_stub):
    stub = use_stub()

    with pytest.raises(ValueError, match="중복"):
        run_graph(draft_graph, create_draft_state(make_tasks("q-1", "q-1")))

    assert stub.seen_ids == []


def test_요청에_없는_문항의_답이면_오류(use_stub):
    use_stub(question_id="other")

    with pytest.raises(ValueError, match="일치하지"):
        run_graph(draft_graph, create_draft_state(make_tasks("q-1")))


def test_내용이_있는데_출처가_없으면_오류(use_stub):
    use_stub(source_chunk_ids=[])

    with pytest.raises(ValueError, match="출처"):
        run_graph(draft_graph, create_draft_state(make_tasks("q-1")))


def test_문항마다_찾은_근거가_서로_섞이지_않음():
    class Model(FakeAlphaModel):
        async def answer(self, messages, *, tool_choice):
            if isinstance(messages[-1], HumanMessage):
                question = messages[-1].content.removeprefix("문항: [회의] ")
                return create_search_message(question)

            assert isinstance(messages[-1], ToolMessage)
            is_first = "chunk-q-1" in messages[-1].content
            text = "첫째 답" if is_first else "둘째 답"

            return to_json_message({**ANSWER, "answer": text})

    class Searcher:
        async def search(self, query, *, run_scope, trace_id):
            chunk_id = f"chunk-{query.query_text.removeprefix('문항 ')}"

            return [make_candidate(chunk_id, f"{chunk_id}의 근거")]

    final = run_graph(
        draft_graph,
        create_draft_state(make_tasks("q-1", "q-2")),
        make_context(Model(), Searcher()),
        max_concurrency=2,
    )

    assert final["answers"] == [
        DraftAnswer("q-1", "첫째 답", ["chunk-q-1"]),
        DraftAnswer("q-2", "둘째 답", ["chunk-q-2"]),
    ]
