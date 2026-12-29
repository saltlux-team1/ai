"""보완 질문 그래프: 채움, 질문, 생략 나누기와 반려 처리."""

import pytest

from app.agents.alphabot.fakes import to_json_message
from app.agents.alphabot.followup_graph import followup_graph
from app.agents.alphabot.models import (
    DraftAnswer,
    FollowupAction,
    FollowupResult,
    ShownEvidence,
    TaskMode,
    WrittenItem,
)
from app.agents.alphabot.outputs import AnswerOutput
from app.agents.alphabot.state import create_followup_state
from app.schemas.common import EvidenceKind
from tests.alphabot_helpers import make_context, make_task, run_graph


def make_output(
    status: str, label: str | None = None, answer: str = ""
) -> AnswerOutput:
    return AnswerOutput(
        status=status,
        evidence=[{"ref": "E1", "label": label}] if label else [],
        answer=answer,
        usedRefs=["E1"] if label else [],
    )


ANSWERED = make_output("채움", "답함", "월요일 9시")
PARTIAL = make_output("채움", "일부", "1단계 매출 마감")
NO_EVIDENCE = make_output("근거없음")
CONFLICT = make_output("충돌")
REFS = {"E1": ShownEvidence(EvidenceKind.CHUNK, "7002")}


def make_empty_task(work_item_id: str):
    return make_task(
        work_item_id,
        question_id=f"q-{work_item_id}",
        section=None,
        name=f"항목 {work_item_id}",
        mode=TaskMode.FILL_OR_ASK,
    )


def make_written_item(work_item_id: str) -> WrittenItem:
    return WrittenItem(
        work_item_id=work_item_id,
        question_id=f"q-{work_item_id}",
        name=f"작성 항목 {work_item_id}",
        content="월말에 매출 자료를 확인하고 정산합니다.",
    )


def make_ask(work_item_id: str) -> FollowupResult:
    return FollowupResult(
        work_item_id, FollowupAction.ASK, question="어떤 순서로 하나요?"
    )


class StubQuestionGraph:
    """항목별로 정해 둔 모델 답과 출처 검사 결과를 돌려준다."""

    def __init__(self, outputs: dict[str, AnswerOutput]) -> None:
        self.outputs = outputs
        self.seen: list[tuple[str, str]] = []

    async def ainvoke(self, state, *, context):
        task = state["task"]
        self.seen.append((task.task_id, task.mode))
        output = self.outputs[task.task_id]
        is_filled = output is ANSWERED
        result = DraftAnswer(
            task.question_id,
            content=output.answer if is_filled else None,
            source_chunk_ids=["7002"] if is_filled else [],
        )

        return {
            "refs": REFS,
            "output": output,
            "result": result,
            "ai_calls": [],
            "tool_calls": [],
        }


class StubModel:
    """관련 항목 고르기는 정해 둔 ID를, 질문 만들기는 정해진 질문을 돌려준다."""

    def __init__(self, related_ids=(), bad_questions: int = 0) -> None:
        self.related_ids = related_ids
        self.bad_questions = bad_questions
        self.question_inputs: list[str] = []
        self.select_calls = 0

    async def select_related(self, messages):
        self.select_calls += 1
        related = [{"workItemId": i, "why": "관련"} for i in self.related_ids]

        return to_json_message({"related": related})

    async def write_question(self, messages):
        self.question_inputs.append(messages[1].content)
        if self.bad_questions:
            self.bad_questions -= 1
            return to_json_message(
                {"question": "E1 근거는 무엇인가요?", "missing": "x"}
            )

        return to_json_message({"question": "어떤 순서로 하나요?", "missing": "순서"})


@pytest.fixture
def run(monkeypatch):
    def run_followup(outputs, model, tasks, reason=None, written_items=()):
        stub = StubQuestionGraph(outputs)
        monkeypatch.setattr("app.agents.alphabot.followup_nodes.question_graph", stub)
        state = create_followup_state(tasks, reason, list(written_items))

        return run_graph(followup_graph, state, make_context(model)), stub

    return run_followup


def test_빈_항목은_답이_있으면_채우고_없으면_질문함(run):
    model = StubModel()

    final, _ = run(
        {"1": ANSWERED, "2": NO_EVIDENCE},
        model,
        [make_empty_task("1"), make_empty_task("2")],
    )

    assert final["ordered_results"] == [
        FollowupResult(
            "1", FollowupAction.FILL, content="월요일 9시", source_chunk_ids=["7002"]
        ),
        make_ask("2"),
    ]
    assert model.select_calls == 0  # 반려가 아니면 관련 항목 고르기를 하지 않는다


def test_근거가_충돌한_항목은_결과에서_빼고_따로_알림(run):
    final, _ = run(
        {"1": CONFLICT, "2": NO_EVIDENCE},
        StubModel(),
        [make_empty_task("1"), make_empty_task("2")],
    )

    assert [result.work_item_id for result in final["ordered_results"]] == ["2"]
    assert final["omitted_ids"] == ["1"]


def test_일부만_확인되면_확인된_내용을_넣어_질문함(run):
    model = StubModel()

    final, _ = run({"1": PARTIAL}, model, [make_empty_task("1")])

    assert final["ordered_results"][0].action == "ask"
    known = "자료에서 확인된 내용: <확인된내용>1단계 매출 마감</확인된내용>"
    assert known in model.question_inputs[0]


def test_반려면_요청에_있는_관련_항목만_골라_질문하고_채우지_않음(run):
    # 모델이 없는 ID(9999)와 중복 ID를 내도 요청에 있는 항목만 남는다
    model = StubModel(related_ids=["9001", "9999", "9001"])

    final, stub = run(
        {"9001": ANSWERED},
        model,
        [],
        reason="정산 순서를 단계별로 적어 주세요.",
        written_items=[make_written_item("9001"), make_written_item("9002")],
    )

    assert stub.seen == [("9001", "질문만")]
    assert final["ordered_results"] == [make_ask("9001")]
    question_input = model.question_inputs[0]
    assert "<반려사유>정산 순서를 단계별로 적어 주세요.</반려사유>" in question_input
    assert "<확인된내용>월요일 9시</확인된내용>" in question_input


def test_반려인데_관련_항목도_빈_항목도_없으면_빈_결과(run):
    final, _ = run(
        {}, StubModel(), [], reason="사유", written_items=[make_written_item("9001")]
    )

    assert final["ordered_results"] == []


def test_질문이_규칙에_어긋나면_한_번_다시_요청함(run):
    model = StubModel(bad_questions=1)

    final, _ = run({"1": NO_EVIDENCE}, model, [make_empty_task("1")])

    assert final["ordered_results"][0].question == "어떤 순서로 하나요?"
    assert len(model.question_inputs) == 2  # 처음 요청 + 정정 메시지를 붙인 재요청 1회


def test_질문이_두_번_어긋나면_전체_실패(run):
    with pytest.raises(ValueError, match="내부 번호"):
        run({"1": NO_EVIDENCE}, StubModel(bad_questions=2), [make_empty_task("1")])
