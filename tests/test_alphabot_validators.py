import json

import pytest
from langchain_core.messages import AIMessage

from app.agents.alphabot.models import DraftAnswer, ShownEvidence
from app.agents.alphabot.outputs import AnswerOutput
from app.agents.alphabot.validators import parse_answer, to_draft_answer
from app.schemas.common import EvidenceKind
from tests.alphabot_helpers import make_task

TASK = make_task()
REFS = {
    "E1": ShownEvidence(EvidenceKind.CHUNK, "7002"),
    "E2": ShownEvidence(EvidenceKind.CHUNK, "7003"),
}


def make_output(status="채움", labels=None, used=None, text="월요일 9시"):
    return AnswerOutput(
        status=status,
        evidence=labels if labels is not None else [{"ref": "E1", "label": "답함"}],
        answer=text,
        usedRefs=used if used is not None else ["E1"],
    )


def test_답에_쓴_근거의_실제_ID를_중복_없이_돌려줌():
    output = make_output(
        labels=[{"ref": "E1", "label": "답함"}, {"ref": "E2", "label": "일부"}],
        used=["E1", "E2", "E1", "E9"],
    )

    assert to_draft_answer(TASK, REFS, output) == DraftAnswer(
        question_id="q-1", content="월요일 9시", source_chunk_ids=["7002", "7003"]
    )


@pytest.mark.parametrize(
    "output",
    [
        make_output(status="근거없음", text="잘못 채운 답"),
        make_output(status="충돌"),
        make_output(labels=[{"ref": "E1", "label": "일부"}]),
        make_output(labels=[{"ref": "E1", "label": "옛버전"}]),
        make_output(used=["E9"]),
        make_output(text="   "),
    ],
)
def test_근거가_부족한_답은_비움(output):
    assert to_draft_answer(TASK, REFS, output) == DraftAnswer(
        question_id="q-1", content=None, source_chunk_ids=[]
    )


def test_텍스트_블록으로_온_답도_읽음():
    payload = make_output().model_dump(by_alias=True)
    text = json.dumps(payload, ensure_ascii=False)
    message = AIMessage(content=[{"type": "text", "text": text}])

    assert parse_answer(message) == make_output()


def test_근거_번호가_겹치거나_필드가_빠지면_형식_오류():
    with pytest.raises(ValueError):
        make_output(
            labels=[{"ref": "E1", "label": "답함"}, {"ref": "E1", "label": "무관"}]
        )
    with pytest.raises(ValueError, match="형식"):
        parse_answer(AIMessage('{"status":"채움","evidence":[]}'))
