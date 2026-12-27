import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import SecretStr

from app.agents.alphabot.fakes import FakeFollowupModel, NoEvidenceModel, no_evidence_search
from app.agents.alphabot.followup_graph import build_followup_graph
from app.agents.alphabot.question_agent import build_question_agent
from app.api.routes.followups import get_followup_graph_factory
from app.core.config import Settings
from app.core.security import InternalCall, require_backend_call
from app.main import app

SCOPE = {"companyId": "11", "handoverId": "501"}
FILLED = {
    "workItemId": "9001",
    "questionId": "803",
    "name": "월말 정산 순서",
    "content": "월말에 매출 자료를 확인하고 정산합니다.",
}
EMPTY = {"workItemId": "9003", "questionId": "805", "name": "거래처 단가"}


def use_settings(monkeypatch, **values):
    """.env를 읽지 않는 설정으로 바꾼다."""

    settings = Settings(
        _env_file=None,
        **{"fake_ai": True, "iapi_012_smoke": False, "openai_api_key": None, **values},
    )
    monkeypatch.setattr("app.api.routes.followups.get_settings", lambda: settings)


@pytest.fixture(autouse=True)
def no_external_calls(monkeypatch):
    """기본은 가짜 모드. 실제 LLM이나 Spring 검색을 부르면 테스트가 실패한다."""

    def blocked(*args, **kwargs):
        raise AssertionError("테스트에서 외부 호출을 하면 안 됩니다")

    use_settings(monkeypatch)
    monkeypatch.setattr("app.api.routes.followups.create_live_model", blocked)
    monkeypatch.setattr("app.agents.alphabot.evidence_client.httpx.post", blocked)


def capture_searches(monkeypatch, candidates: list[dict]) -> list[dict]:
    """IAPI-012 대신 정해 둔 근거를 돌려주고, 받은 요청을 모은다."""

    calls: list[dict] = []

    def fake_post(url, *, headers, json, timeout):
        calls.append({"url": url, "headers": headers, "json": json})
        return httpx.Response(
            200, json={"candidates": candidates}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr("app.agents.alphabot.evidence_client.httpx.post", fake_post)
    return calls


class AnsweringModel(NoEvidenceModel):
    """실제 모델 자리에 넣는 가짜. 검색 뒤에는 E1로 답하고, 나머지는 보완 질문 가짜 모델을 따른다."""

    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            answer = {
                "status": "채움",
                "evidence": [{"ref": "E1", "label": "답함"}],
                "answer": "단가는 개당 500원이다.",
                "usedRefs": ["E1"],
            }
            return AIMessage(content=json.dumps(answer, ensure_ascii=False))
        if messages[-1].content.startswith("문항:") and "find_evidence" in messages[0].content:
            return super().invoke(messages)
        return FakeFollowupModel().invoke(messages)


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
    # Spring FollowupAiClient가 X-Run-Scope에 서명하는 실행 ID와 같아야 한다
    assert body["conversationId"] == "run-followup-501-trace-1"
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


def test_missing_openai_key_is_reported_as_unconfigured(monkeypatch):
    use_settings(monkeypatch, fake_ai=False, ai_service_token=SecretStr("test-only-token"))

    response = post({"scope": SCOPE, "emptyItems": [EMPTY], "rejectionReason": None})

    assert response.status_code == 503
    assert response.json()["businessCode"] == "AI_PROVIDER_UNCONFIGURED"
    assert response.json()["retryable"] is False


def test_request_conflict_is_rejected_before_checking_openai_key(monkeypatch):
    use_settings(monkeypatch, fake_ai=False)

    response = post(
        {"scope": SCOPE, "emptyItems": [], "rejectionReason": None, "filledItems": [FILLED]}
    )

    assert response.status_code == 422


def test_live_mode_connects_search_and_model_to_both_graphs(monkeypatch):
    use_settings(
        monkeypatch,
        fake_ai=False,
        openai_api_key=SecretStr("test-only-key"),
        ai_service_token=SecretStr("test-only-token"),
        backend_base_url="http://spring.test",
    )
    monkeypatch.setattr(
        "app.api.routes.followups.create_live_model", lambda settings: AnsweringModel()
    )
    calls = capture_searches(
        monkeypatch,
        [
            {
                "evidence": {"kind": "chunk", "id": "7002"},
                "text": "단가는 개당 500원",
                "source": {"date": "2026-12-01"},
            }
        ],
    )

    response = post(
        {
            "scope": SCOPE,
            "emptyItems": [EMPTY],
            "rejectionReason": "정산 순서를 단계별로 적어 주세요.",
            "filledItems": [FILLED],
        }
    )

    assert response.status_code == 200
    # 빈 항목은 근거로 채우고, 이미 글이 있는 항목은 근거가 있어도 질문만 한다
    assert response.json()["results"] == [
        {
            "workItemId": "9003",
            "action": "fill",
            "content": "단가는 개당 500원이다.",
            "sourceChunkIds": ["7002"],
        },
        {"workItemId": "9001", "action": "ask", "question": "월말 정산 순서에 대해 알려 주시겠어요?"},
    ]
    assert len(calls) == 2
    for call in calls:
        assert call["url"] == "http://spring.test/internal/v1/evidence-searches"
        assert call["headers"]["X-Run-Scope"] == "test-scope"
        assert call["headers"]["X-Trace-Id"] == "trace-1"
        assert call["json"]["scope"] == SCOPE
        assert call["json"]["conversationId"] == response.json()["conversationId"]
        assert len(call["json"]["queryVector"]) == 3072


def test_smoke_mode_calls_search_without_live_model(monkeypatch):
    use_settings(monkeypatch, iapi_012_smoke=True, ai_service_token=SecretStr("test-only-token"))
    calls = capture_searches(monkeypatch, [])

    response = post({"scope": SCOPE, "emptyItems": [EMPTY], "rejectionReason": None})

    assert response.status_code == 200
    assert response.json()["results"][0]["action"] == "ask"
    assert [call["json"]["queryText"] for call in calls] == ["거래처 단가"]
