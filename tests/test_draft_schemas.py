import pytest
from pydantic import ValidationError

from app.api.routes.drafts import draft_tasks
from app.schemas.drafts import DraftRequest, DraftResponse

REQUEST = {
    "scope": {"companyId": "11", "handoverId": "501"},
    "questions": [
        {"questionId": "801", "section": "거래처", "name": "주요 거래처 단가", "required": True}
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


def test_draft_request_accepts_documented_fields_and_nullable_confirmed_question():
    request = DraftRequest.model_validate(REQUEST)
    assert request.scope.handover_id == "501"
    assert request.questions[0].question_id == "801"
    assert request.confirmed_values[0].question_id is None
    assert draft_tasks(request) == [
        {
            "task_id": "801",
            "question_id": "801",
            "section": "거래처",
            "name": "주요 거래처 단가",
            "required": True,
            "mode": "채움",
            "existing_content": None,
        }
    ]


def test_draft_request_rejects_missing_confirmed_values_and_unknown_fields():
    with pytest.raises(ValidationError):
        DraftRequest.model_validate({"scope": REQUEST["scope"], "questions": []})
    with pytest.raises(ValidationError):
        DraftRequest.model_validate({**REQUEST, "unexpected": 1})


def test_draft_response_uses_documented_camel_case_fields():
    response = DraftResponse(
        conversation_id="run-draft-501-1",
        answers=[
            {"question_id": "801", "content": None, "source_chunk_ids": []}
        ],
        ai_calls=[],
        tool_calls=[],
    )
    assert response.model_dump(by_alias=True) == {
        "conversationId": "run-draft-501-1",
        "answers": [{"questionId": "801", "content": None, "sourceChunkIds": []}],
        "aiCalls": [],
        "toolCalls": [],
    }
