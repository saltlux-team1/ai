"""IAPI-011 POST /internal/v1/trace-deletions API 테스트."""

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_trace_deleter
from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.main import app
from app.services.trace_deletion_service import (
    LangSmithTraceDeleter,
    TracedRun,
)
from tests.test_trace_deletion_service import MINE, FakeStore

URL = "/internal/v1/trace-deletions"
TOKEN = "test-backend-token"
BODY = {"scope": {"companyId": "1", "handoverId": "2"}}
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "X-Run-Scope": "scope",
    "X-Trace-Id": "trace-1",
}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("BACKEND_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("FAKE_AI", "false")
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    get_settings.cache_clear()
    yield
    app.dependency_overrides.clear()
    get_settings.cache_clear()


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def use(store: FakeStore, timeout: float = 5.0) -> FakeStore:
    app.dependency_overrides[get_trace_deleter] = lambda: LangSmithTraceDeleter(
        store, timeout
    )
    return store


def test_deletes_and_repeating_is_safe(client):
    use(FakeStore([TracedRun("t1", MINE), TracedRun("t2", MINE)]))
    first = client.post(URL, json=BODY, headers=HEADERS)
    assert first.status_code == 200
    assert first.json() == {"deletedCount": 2}

    again = client.post(URL, json=BODY, headers=HEADERS)
    assert again.status_code == 200
    assert again.json() == {"deletedCount": 0}


@pytest.mark.parametrize(
    ("store", "timeout", "status", "code"),
    [
        (
            FakeStore(
                [TracedRun("t", MINE)],
                error=AiServerError(ErrorCode.LANGSMITH_UNAVAILABLE),
            ),
            5.0,
            503,
            "LANGSMITH_UNAVAILABLE",
        ),
        (FakeStore(delay=5), 0.05, 504, "LANGSMITH_TIMEOUT"),
    ],
)
def test_langsmith_errors(client, store, timeout, status, code):
    use(store, timeout)
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == status
    assert res.json()["businessCode"] == code
    assert res.json()["retryable"] is True


def test_no_langsmith_key_is_unavailable(client):
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 503
    assert res.json()["businessCode"] == "LANGSMITH_UNAVAILABLE"


def test_fake_ai_without_key_returns_zero(client, monkeypatch):
    monkeypatch.setenv("FAKE_AI", "true")
    get_settings.cache_clear()
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 200
    assert res.json() == {"deletedCount": 0}


@pytest.mark.parametrize(
    ("header", "value", "status", "code"),
    [
        ("Authorization", "Bearer x", 401, "SERVICE_UNAUTHORIZED"),
        ("X-Run-Scope", " ", 401, "RUN_SCOPE_INVALID"),
        ("X-Trace-Id", " ", 422, "INVALID_REQUEST"),
    ],
)
def test_guards(client, header, value, status, code):
    store = use(FakeStore([TracedRun("t", MINE)]))
    res = client.post(URL, json=BODY, headers=HEADERS | {header: value})
    assert res.status_code == status
    assert res.json()["businessCode"] == code
    assert store.batches == []


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({}, "GRAPH_SCOPE_REQUIRED"),
        ({"scope": {"companyId": "1"}}, "GRAPH_SCOPE_REQUIRED"),
        ({"scope": {"companyId": "1", "handoverId": '2")'}}, "INVALID_REQUEST"),
        (BODY | {"all": True}, "INVALID_REQUEST"),
    ],
)
def test_invalid_body(client, body, code):
    store = use(FakeStore([TracedRun("t", MINE)]))
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 422
    assert res.json()["businessCode"] == code
    assert store.batches == []
