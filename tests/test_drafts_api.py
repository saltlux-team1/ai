from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.agents.alphabot.draft_graph import build_draft_graph
from app.agents.alphabot.fakes import NoEvidenceModel, no_evidence_search
from app.agents.alphabot.question_agent import build_question_agent
from app.api.routes.drafts import get_draft_graph, get_draft_graph_factory
from app.core.config import Settings
from app.core.security import InternalCall, require_backend_call
from app.main import app

REQUEST = {
    "scope": {"companyId": "11", "handoverId": "501"},
    "questions": [
        {"questionId": "801", "section": "거래처", "name": "단가", "required": True},
        {"questionId": "802", "section": "회의", "name": "시간", "required": False},
    ],
    "confirmedValues": [],
}

def test_draft_api_returns_one_empty_answer_per_question_with_fake_evidence(monkeypatch):
    settings = Settings(_env_file=None, fake_ai=True, iapi_012_smoke=False)
    monkeypatch.setattr("app.api.routes.drafts.get_settings", lambda: settings)
    
    graph = build_draft_graph(build_question_agent(NoEvidenceModel(), no_evidence_search))
    app.dependency_overrides[require_backend_call] = lambda: InternalCall(
        run_scope="test-scope", trace_id="trace-1"
    )
    app.dependency_overrides[get_draft_graph_factory] = lambda: lambda: graph
    try:
        response = TestClient(app).post("/internal/v1/drafts", json=REQUEST)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["conversationId"].startswith("run-draft-501-")
    assert body["answers"] == [
        {"questionId": "801", "content": None, "sourceChunkIds": []},
        {"questionId": "802", "content": None, "sourceChunkIds": []},
    ]
    assert body["aiCalls"] == []
    assert body["toolCalls"] == []


def test_draft_api_rejects_missing_scope_id_before_graph_runs():
    app.dependency_overrides[require_backend_call] = lambda: InternalCall(
        run_scope="test-scope", trace_id="trace-1"
    )
    try:
        response = TestClient(app).post(
            "/internal/v1/drafts",
            json={**REQUEST, "scope": {"companyId": "11"}},
            headers={"X-Trace-Id": "trace-1"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
    assert response.json()["businessCode"] == "GRAPH_SCOPE_REQUIRED"


def test_fake_mode_runs_through_service_auth_without_external_calls(monkeypatch):
    settings = Settings(
        _env_file=None,
        fake_ai=True,
        iapi_012_smoke=False,
        backend_service_token=SecretStr("test-only-token"),
    )
    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    monkeypatch.setattr("app.core.security.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.routes.drafts.get_settings", lambda: settings)
    get_draft_graph.cache_clear()
    try:
        with TestClient(app) as client:
            response = client.post(
                "/internal/v1/drafts",
                json=REQUEST,
                headers={
                    "Authorization": "Bearer test-only-token",
                    "X-Run-Scope": "local-test-scope",
                    "X-Trace-Id": "trace-test",
                },
            )
    finally:
        get_draft_graph.cache_clear()

    assert response.status_code == 200
    assert [answer["questionId"] for answer in response.json()["answers"]] == [
        "801",
        "802",
    ]
