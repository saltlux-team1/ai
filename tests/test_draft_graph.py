import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.alphabot.draft_graph import build_draft_graph
from app.agents.alphabot.question_agent import build_question_agent
from app.agents.alphabot.state import initial_draft_run_state


def task(question_id: str) -> dict:
    return {
        "task_id": question_id,
        "question_id": question_id,
        "section": "회의",
        "name": f"문항 {question_id}",
        "required": True,
        "mode": "채움",
        "existing_content": None,
    }


class StubQuestionAgent:
    def __init__(self, answer_override=None):
        self.seen = []
        self.answer_override = answer_override

    def invoke(self, state):
        assert state["messages"] == []
        assert state["refs"] == {}
        assert state["tool_count"] == 0
        question_id = state["task"]["question_id"]
        self.seen.append(question_id)
        answer = {
            "questionId": question_id,
            "content": f"답 {question_id}",
            "sourceChunkIds": [f"chunk-{question_id}"],
        }
        if self.answer_override is not None:
            answer = self.answer_override(answer)
        return {"result": answer}


def test_parent_runs_each_question_and_preserves_input_order():
    agent = StubQuestionAgent()
    tasks = [task("q-3"), task("q-1"), task("q-2")]

    result = build_draft_graph(agent).invoke(
        initial_draft_run_state(tasks), config={"max_concurrency": 3}
    )

    assert set(agent.seen) == {"q-1", "q-2", "q-3"}
    assert [answer["questionId"] for answer in result["answers"]] == ["q-3", "q-1", "q-2"]
    assert [answer["sourceChunkIds"] for answer in result["answers"]] == [
        ["chunk-q-3"],
        ["chunk-q-1"],
        ["chunk-q-2"],
    ]


def test_empty_tasks_do_not_call_question_agent():
    agent = StubQuestionAgent()
    result = build_draft_graph(agent).invoke(initial_draft_run_state([]))
    assert result["answers"] == []
    assert agent.seen == []


def test_duplicate_question_id_is_rejected_before_dispatch():
    agent = StubQuestionAgent()
    with pytest.raises(ValueError, match="중복"):
        build_draft_graph(agent).invoke(initial_draft_run_state([task("q-1"), task("q-1")]))
    assert agent.seen == []


def test_parent_rejects_mismatched_child_result():
    agent = StubQuestionAgent(lambda answer: {**answer, "questionId": "other"})
    with pytest.raises(ValueError, match="일치하지"):
        build_draft_graph(agent).invoke(initial_draft_run_state([task("q-1")]))


def test_parent_rejects_content_without_source():
    agent = StubQuestionAgent(lambda answer: {**answer, "sourceChunkIds": []})
    with pytest.raises(ValueError, match="출처"):
        build_draft_graph(agent).invoke(initial_draft_run_state([task("q-1")]))


def test_parent_with_real_question_graph_keeps_evidence_per_question():
    class Model:
        def bind_tools(self, tools, *, tool_choice, parallel_tool_calls):
            return self

        def invoke(self, messages):
            if isinstance(messages[-1], HumanMessage):
                question = messages[-1].content.removeprefix("문항: [회의] ")
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "find_evidence",
                            "args": {"query_text": question},
                            "id": f"call-{question}",
                            "type": "tool_call",
                        }
                    ],
                )
            assert isinstance(messages[-1], ToolMessage)
            evidence = messages[-1].content
            answer = "첫째 답" if "chunk-q-1" in evidence else "둘째 답"
            return AIMessage(
                content=json.dumps(
                    {
                        "status": "채움",
                        "evidence": [{"ref": "E1", "label": "답함"}],
                        "answer": answer,
                        "usedRefs": ["E1"],
                    },
                    ensure_ascii=False,
                )
            )

    def search(query):
        question_id = query.removeprefix("문항 ")
        return [
            {
                "kind": "chunk",
                "id": f"chunk-{question_id}",
                "text": f"chunk-{question_id}의 근거",
                "date": None,
            }
        ]

    question_agent = build_question_agent(Model(), search)
    result = build_draft_graph(question_agent).invoke(
        initial_draft_run_state([task("q-1"), task("q-2")]),
        config={"max_concurrency": 2},
    )

    assert result["answers"] == [
        {"questionId": "q-1", "content": "첫째 답", "sourceChunkIds": ["chunk-q-1"]},
        {"questionId": "q-2", "content": "둘째 답", "sourceChunkIds": ["chunk-q-2"]},
    ]
