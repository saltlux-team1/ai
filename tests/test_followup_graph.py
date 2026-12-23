import json

import pytest
from langchain_core.messages import AIMessage

from app.agents.alphabot.followup_graph import (
    QUESTION_SYSTEM_PROMPT,
    SELECT_SYSTEM_PROMPT,
    build_followup_graph,
)
from app.agents.alphabot.state import initial_followup_run_state
from app.agents.alphabot.validators import AgentAnswer


def empty_task(work_item_id: str) -> dict:
    return {
        "task_id": work_item_id,
        "question_id": f"q-{work_item_id}",
        "section": None,
        "name": f"항목 {work_item_id}",
        "required": True,
        "mode": "채움또는질문",
        "existing_content": None,
    }


def filled(work_item_id: str) -> dict:
    return {
        "work_item_id": work_item_id,
        "question_id": f"q-{work_item_id}",
        "name": f"작성 항목 {work_item_id}",
        "content": "월말에 매출 자료를 확인하고 정산합니다.",
    }


ANSWERED = AgentAnswer(
    status="채움",
    evidence=[{"ref": "E1", "label": "답함"}],
    answer="월요일 9시",
    usedRefs=["E1"],
)
PARTIAL = AgentAnswer(
    status="채움",
    evidence=[{"ref": "E1", "label": "일부"}],
    answer="1단계 매출 마감",
    usedRefs=["E1"],
)
NO_EVIDENCE = AgentAnswer(status="근거없음", evidence=[], answer="", usedRefs=[])
CONFLICT = AgentAnswer(status="충돌", evidence=[], answer="", usedRefs=[])
REFS = {"E1": {"kind": "chunk", "id": "7002", "date": None}}


class StubAgent:
    """work_item_id별로 정해 둔 모델 답변과 출처 검사 결과를 돌려준다."""

    def __init__(self, outputs: dict):
        self.outputs = outputs
        self.seen = []

    def invoke(self, state):
        task = state["task"]
        self.seen.append((task["task_id"], task["mode"]))
        output = self.outputs[task["task_id"]]
        filled_ok = output is ANSWERED
        return {
            "refs": REFS,
            "output": output,
            "result": {
                "questionId": task["question_id"],
                "content": output.answer if filled_ok else None,
                "sourceChunkIds": ["7002"] if filled_ok else [],
            },
        }


class StubModel:
    """관련 항목 고르기는 정해 둔 ID를, 질문 만들기는 받은 입력이 담긴 질문을 돌려준다."""

    def __init__(self, related=None, bad_questions=0):
        self.related = related or []
        self.bad_questions = bad_questions
        self.question_inputs = []
        self.select_calls = 0

    def invoke(self, messages):
        system = messages[0].content
        if system == SELECT_SYSTEM_PROMPT:
            self.select_calls += 1
            output = {"related": [{"workItemId": i, "why": "관련"} for i in self.related]}
        elif system == QUESTION_SYSTEM_PROMPT:
            self.question_inputs.append(messages[1].content)
            if self.bad_questions:
                self.bad_questions -= 1
                output = {"question": "E1 근거는 무엇인가요?", "missing": "x"}
            else:
                output = {"question": "어떤 순서로 하나요?", "missing": "순서"}
        else:
            raise AssertionError("알 수 없는 프롬프트")
        return AIMessage(content=json.dumps(output, ensure_ascii=False))


def run(agent, model, tasks, reason=None, filled_items=()):
    graph = build_followup_graph(agent, model)
    return graph.invoke(
        initial_followup_run_state(tasks, reason, list(filled_items)),
        config={"max_concurrency": 5},
    )


def test_empty_items_fill_when_answered_and_ask_when_no_evidence():
    agent = StubAgent({"1": ANSWERED, "2": NO_EVIDENCE})
    model = StubModel()

    result = run(agent, model, [empty_task("1"), empty_task("2")])

    assert result["output"] == [
        {"workItemId": "1", "action": "fill", "content": "월요일 9시", "sourceChunkIds": ["7002"]},
        {"workItemId": "2", "action": "ask", "question": "어떤 순서로 하나요?"},
    ]
    assert model.select_calls == 0  # 반려가 아니면 관련 항목 고르기를 하지 않는다


def test_conflict_item_is_omitted_and_reported():
    agent = StubAgent({"1": CONFLICT, "2": NO_EVIDENCE})

    result = run(agent, StubModel(), [empty_task("1"), empty_task("2")])

    assert [r["workItemId"] for r in result["output"]] == ["2"]
    assert result["omitted"] == ["1"]


def test_partial_evidence_asks_with_known_content():
    model = StubModel()

    result = run(StubAgent({"1": PARTIAL}), model, [empty_task("1")])

    assert result["output"][0]["action"] == "ask"
    assert "자료에서 확인된 내용: <확인된내용>1단계 매출 마감</확인된내용>" in model.question_inputs[0]


def test_rejection_selects_only_known_filled_items_and_never_fills_them():
    # 모델이 없는 ID(9999)와 중복 ID를 내도 filledItems 안의 ID만 남는다
    model = StubModel(related=["9001", "9999", "9001"])
    agent = StubAgent({"9001": ANSWERED})

    result = run(
        agent,
        model,
        [],
        reason="정산 순서를 단계별로 적어 주세요.",
        filled_items=[filled("9001"), filled("9002")],
    )

    assert agent.seen == [("9001", "질문만")]
    assert result["output"] == [
        {"workItemId": "9001", "action": "ask", "question": "어떤 순서로 하나요?"}
    ]
    question_input = model.question_inputs[0]
    assert "<반려사유>정산 순서를 단계별로 적어 주세요.</반려사유>" in question_input
    assert "<확인된내용>월요일 9시</확인된내용>" in question_input


def test_rejection_with_no_related_and_no_empty_items_returns_empty():
    result = run(StubAgent({}), StubModel(related=[]), [], reason="사유", filled_items=[filled("9001")])

    assert result["output"] == []


def test_invalid_question_is_retried_once():
    model = StubModel(bad_questions=1)

    result = run(StubAgent({"1": NO_EVIDENCE}), model, [empty_task("1")])

    assert result["output"][0]["question"] == "어떤 순서로 하나요?"
    assert len(model.question_inputs) == 2  # 처음 요청 + 정정 메시지를 붙인 재요청 1회


def test_invalid_question_twice_fails_whole_run():
    with pytest.raises(ValueError, match="내부 번호"):
        run(StubAgent({"1": NO_EVIDENCE}), StubModel(bad_questions=2), [empty_task("1")])
