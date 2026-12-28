"""IAPI-007 라우트: 인증, 요청 검증, 키가 없을 때의 503.

답 만들기(그래프)는 test_betabot_graph.py에서 확인한다.
"""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import get_settings
from app.main import app

URL = "/internal/v1/beta-answers"
TOKEN = "test-backend-token"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        get_settings(), "backend_service_token", SecretStr(TOKEN), raising=True
    )
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def headers(**overrides):
    h = {
        "Authorization": f"Bearer {TOKEN}",
        "X-Run-Scope": "scope-token",
        "X-Trace-Id": "trace-1",
    }
    h.update(overrides)
    return {k: v for k, v in h.items() if v is not None}


def body(**overrides):
    b = {
        "scope": {"companyId": "11", "handoverId": "501"},
        "question": "한빛상사 단가가 얼마예요?",
        "history": [],
    }
    b.update(overrides)
    return b


def test_토큰이_틀리면_401(client):
    r = client.post(URL, json=body(), headers=headers(Authorization="Bearer wrong"))
    assert r.status_code == 401
    assert r.json()["businessCode"] == "SERVICE_UNAUTHORIZED"


def test_토큰이_없으면_401(client):
    r = client.post(URL, json=body(), headers=headers(Authorization=None))
    assert r.status_code == 401
    assert r.json()["businessCode"] == "SERVICE_UNAUTHORIZED"


def test_실행_범위_헤더가_없으면_401(client):
    r = client.post(URL, json=body(), headers=headers(**{"X-Run-Scope": None}))
    assert r.status_code == 401
    assert r.json()["businessCode"] == "RUN_SCOPE_INVALID"


def test_건_ID가_없으면_422_GRAPH_SCOPE_REQUIRED(client):
    r = client.post(URL, json=body(scope={"companyId": "11"}), headers=headers())
    assert r.status_code == 422
    assert r.json()["businessCode"] == "GRAPH_SCOPE_REQUIRED"
    assert r.json()["errors"][0]["field"] == "scope.handoverId"


def test_ID_형식이_틀리면_422_INVALID_REQUEST(client):
    r = client.post(
        URL,
        json=body(scope={"companyId": "0", "handoverId": "501"}),
        headers=headers(),
    )
    assert r.status_code == 422
    assert r.json()["businessCode"] == "INVALID_REQUEST"


def test_빈_질문은_422(client):
    r = client.post(URL, json=body(question="   "), headers=headers())
    assert r.status_code == 422
    assert r.json()["businessCode"] == "INVALID_REQUEST"


def test_긴_질문은_422(client):
    too_long = "가" * (get_settings().beta_question_max_chars + 1)
    r = client.post(URL, json=body(question=too_long), headers=headers())
    assert r.status_code == 422
    assert r.json()["businessCode"] == "INVALID_REQUEST"


def test_history가_없으면_422(client):
    b = body()
    del b["history"]
    r = client.post(URL, json=b, headers=headers())
    assert r.status_code == 422


def test_계약에_없는_필드는_422(client):
    r = client.post(URL, json=body(extra="x"), headers=headers())
    assert r.status_code == 422
    assert r.json()["businessCode"] == "INVALID_REQUEST"


def test_OpenAI_키가_없으면_503(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "fake_ai", False)
    monkeypatch.setattr(get_settings(), "openai_api_key", None)
    r = client.post(URL, json=body(), headers=headers())
    assert r.status_code == 503
    assert r.json()["businessCode"] == "AI_PROVIDER_UNCONFIGURED"
    assert r.json()["traceId"] == "trace-1"
