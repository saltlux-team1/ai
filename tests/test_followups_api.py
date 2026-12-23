from fastapi.testclient import TestClient

from app.agents.alphabot.fakes import FakeFollowupModel, NoEvidenceModel, no_evidence_search
from app.agents.alphabot.followup_graph import build_followup_graph
from app.agents.alphabot.question_agent import build_question_agent
from app.api.routes.followups import get_followup_graph_factory
from app.core.security import InternalCall, require_backend_call
from app.main import app

SCOPE = {"companyId": "11", "handoverId": "501"}
FILLED = {
    "workItemId": "9001",
    "questionId": "803",
    "name": "월말 정산 순서",
    "content": "월말에 매출 자료를 확인하고 정산합니다.",
}


def post(body: dict):
    graph = build_followup_graph(
        build_question_agent(NoEvidenceModel(), no_evidence_search), FakeFollowupModel()
    )
    app.dependency_overrides[require_backend_call] = lambda: InternalCall(
        run_scope="test-scope", trace_id="trace-1"
    )
    app.dependency_overrides[get_followup_graph_factory] = lambda: lambda: graph
    try:
        return TestClient(app).post(
            "/internal/v1/followups", json=body, headers={"X-Trace-Id": "trace-1"}
        )
    finally:
        app.dependency_overrides.clear()


def test_empty_item_without_evidence_returns_ask_only_fields():
    response = post(
        {
            "scope": SCOPE,
            "emptyItems": [{"workItemId": "9003", "questionId": "805", "name": "거래처 단가"}],
            "rejectionReason": None,
        }
    )

    assert response.status_code == 200
    body = response.json()
    assert body["conversationId"].startswith("run-followup-501-")
    assert body["results"] == [
        {"workItemId": "9003", "action": "ask", "question": "거래처 단가에 대해 알려 주시겠어요?"}
    ]
    assert body["aiCalls"] == []
    assert body["toolCalls"] == []


def test_rejection_with_empty_items_list_asks_related_filled_item():
    response = post(
        {
            "scope": SCOPE,
            "emptyItems": [],
            "rejectionReason": "정산 순서를 단계별로 적어 주세요.",
            "filledItems": [FILLED],
        }
    )

    assert response.status_code == 200
    assert response.json()["results"] == [
        {"workItemId": "9001", "action": "ask", "question": "월말 정산 순서에 대해 알려 주시겠어요?"}
    ]


def test_filled_items_without_rejection_is_rejected():
    response = post(
        {"scope": SCOPE, "emptyItems": [], "rejectionReason": None, "filledItems": [FILLED]}
    )

    assert response.status_code == 422
    body = response.json()
    assert body["businessCode"] == "INVALID_REQUEST"
    assert body["errors"] == [{"field": "filledItems", "reason": "rejection_reason_missing"}]
    assert "월말" not in response.text  # 입력값은 응답에 넣지 않는다


def test_same_item_as_empty_and_filled_is_rejected():
    response = post(
        {
            "scope": SCOPE,
            "emptyItems": [{"workItemId": "9001", "questionId": "803", "name": "월말 정산 순서"}],
            "rejectionReason": "사유",
            "filledItems": [FILLED],
        }
    )

    assert response.status_code == 422
    assert response.json()["errors"] == [{"field": "filledItems.0.workItemId", "reason": "duplicate"}]


def test_rejection_reason_field_is_required():
    response = post({"scope": SCOPE, "emptyItems": []})

    assert response.status_code == 422
    assert response.json()["businessCode"] == "INVALID_REQUEST"
