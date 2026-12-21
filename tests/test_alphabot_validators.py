import json

import pytest
from langchain_core.messages import AIMessage

from app.agents.alphabot.validators import (
    AgentAnswer,
    parse_agent_answer,
    validate_draft_answer,
)

TASK = {
    "task_id": "q-1",
    "question_id": "q-1",
    "section": "회의",
    "name": "정기 회의 시간",
    "required": True,
    "mode": "채움",
    "existing_content": None,
}
REFS = {
    "E1": {"kind": "chunk", "id": "7002", "date": "2026-11-03"},
    "E2": {"kind": "chunk", "id": "7003", "date": "2026-06-01"},
}


def answer(status="채움", labels=None, used=None, text="월요일 9시"):
    return AgentAnswer(
        status=status,
        evidence=labels if labels is not None else [{"ref": "E1", "label": "답함"}],
        answer=text,
        usedRefs=used if used is not None else ["E1"],
    )


def test_valid_source_and_duplicate_ids():
    output = answer(
        labels=[{"ref": "E1", "label": "답함"}, {"ref": "E2", "label": "일부"}],
        used=["E1", "E2", "E1", "E9"],
    )
    assert validate_draft_answer(TASK, REFS, output) == {
        "questionId": "q-1",
        "content": "월요일 9시",
        "sourceChunkIds": ["7002", "7003"],
    }


@pytest.mark.parametrize(
    "output",
    [
        answer(status="근거없음", text="잘못 채운 답"),
        answer(status="충돌"),
        answer(labels=[{"ref": "E1", "label": "일부"}]),
        answer(labels=[{"ref": "E1", "label": "옛버전"}]),
        answer(used=["E9"]),
        answer(text="   "),
    ],
)
def test_unsupported_answer_becomes_empty(output):
    assert validate_draft_answer(TASK, REFS, output) == {
        "questionId": "q-1",
        "content": None,
        "sourceChunkIds": [],
    }


def test_responses_api_text_block_is_parsed():
    payload = answer().model_dump()
    message = AIMessage(content=[{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}])
    assert parse_agent_answer(message) == answer()


def test_invalid_label_or_duplicate_ref_fails_format_validation():
    with pytest.raises(ValueError):
        AgentAnswer(
            status="채움",
            evidence=[{"ref": "E1", "label": "답함"}, {"ref": "E1", "label": "무관"}],
            answer="답",
            usedRefs=["E1"],
        )
    with pytest.raises(ValueError, match="형식"):
        parse_agent_answer(AIMessage(content='{"status":"채움","evidence":[]}'))
