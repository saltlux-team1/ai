"""IAPI-004 라우트: 인증, 요청 검증, 가짜 모드 응답."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.core.security import InternalCall, require_backend_call
from app.main import app

URL = "/internal/v1/drafts"
REQUEST = {
    "scope": {"companyId": "11", "handoverId": "501"},
    "questions": [
        {"questionId": "801", "section": "거래처", "name": "단가", "required": True},
        {"questionId": "802", "section": "회의", "name": "시간", "required": False},
    ],
    "confirmedValues": [],
}


@pytest.fixture
def settings(monkeypatch) -> Settings:
    """.env를 읽지 않는 가짜 모드 설정."""
    fake_settings = Settings(
        _env_file=None,
        fake_ai=True,
        iapi_012_smoke=False,
        backend_service_token=SecretStr("test-only-token"),
    )
    for module in ("app.main", "app.core.security", "app.api.dependencies"):
        monkeypatch.setattr(f"{module}.get_settings", lambda: fake_settings)

    return fake_settings


@pytest.fixture
def without_auth():
    app.dependency_overrides[require_backend_call] = lambda: InternalCall(
        run_scope="test-scope", trace_id="trace-1"
    )
    yield
    app.dependency_overrides.clear()


def test_근거가_없으면_문항마다_빈_답을_돌려줌(settings, without_auth):
    response = TestClient(app).post(URL, json=REQUEST)

    assert response.status_code == 200
    body = response.json()
    # Spring이 X-Run-Scope에 서명하는 실행 ID와 같아야 한다
    assert body["conversationId"] == "run-draft-501-trace-1"
    assert body["answers"] == [
        {"questionId": "801", "content": None, "sourceChunkIds": []},
        {"questionId": "802", "content": None, "sourceChunkIds": []},
    ]
    call_refs = [call["callRef"] for call in body["aiCalls"]]
    assert call_refs == ["801-c1", "801-c2", "802-c1", "802-c2"]
    assert {call["purpose"] for call in body["aiCalls"]} == {"draft"}
    assert [call["callRef"] for call in body["toolCalls"]] == ["801-c1", "802-c1"]


def test_건_ID가_없으면_422(without_auth):
    response = TestClient(app).post(
        URL,
        json={**REQUEST, "scope": {"companyId": "11"}},
        headers={"X-Trace-Id": "trace-1"},
    )

    assert response.status_code == 422
    assert response.json()["businessCode"] == "GRAPH_SCOPE_REQUIRED"


def test_가짜_모드는_서비스_인증을_거쳐_외부_호출_없이_답함(settings):
    with TestClient(app) as client:
        response = client.post(
            URL,
            json=REQUEST,
            headers={
                "Authorization": "Bearer test-only-token",
                "X-Run-Scope": "local-test-scope",
                "X-Trace-Id": "trace-test",
            },
        )

    assert response.status_code == 200
    answers = response.json()["answers"]
    assert [answer["questionId"] for answer in answers] == ["801", "802"]
