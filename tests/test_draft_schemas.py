import pytest
from pydantic import ValidationError

from app.agents.alphabot.models import Task, TaskMode
from app.schemas.drafts import DraftRequest, DraftResponse
from app.services.draft_service import to_tasks

REQUEST = {
    "scope": {"companyId": "11", "handoverId": "501"},
    "questions": [
        {
            "questionId": "801",
            "section": "거래처",
            "name": "주요 거래처 단가",
            "required": True,
        }
    ],
    "confirmedValues": [
        {
            "questionId": None,
            "value": "1,200원",
            "decidedOn": None,
            "sourceChunkIds": ["7002"],
        }
    ],
}


def test_명세대로_온_요청을_읽고_문항을_작업으로_바꿈():
    request = DraftRequest.model_validate(REQUEST)
    assert request.scope.handover_id == "501"
    assert request.questions[0].question_id == "801"
    assert request.confirmed_values[0].question_id is None
    assert to_tasks(request) == [
        Task(
            task_id="801",
            question_id="801",
            section="거래처",
            name="주요 거래처 단가",
            mode=TaskMode.FILL,
            existing_content=None,
        )
    ]


def test_필드가_빠지거나_명세에_없는_필드가_오면_거절():
    with pytest.raises(ValidationError):
        DraftRequest.model_validate({"scope": REQUEST["scope"], "questions": []})
    with pytest.raises(ValidationError):
        DraftRequest.model_validate({**REQUEST, "unexpected": 1})


def test_응답_필드는_camelCase():
    response = DraftResponse(
        conversation_id="run-draft-501-1",
        answers=[{"question_id": "801", "content": None, "source_chunk_ids": []}],
        ai_calls=[],
        tool_calls=[],
    )
    assert response.model_dump(by_alias=True) == {
        "conversationId": "run-draft-501-1",
        "answers": [{"questionId": "801", "content": None, "sourceChunkIds": []}],
        "aiCalls": [],
        "toolCalls": [],
    }
