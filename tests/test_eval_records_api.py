"""IAPI-010 POST /internal/v1/eval-records API 테스트."""

import copy

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_recorder
from app.core.config import get_settings
from app.main import app
from app.services.eval_record_service import LangSmithRecorder
from tests.test_eval_record_service import BODY, RECORD_ID, FakeStore

URL = "/internal/v1/eval-records"
TOKEN = "test-backend-token"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "X-Run-Scope": "scope",
    "X-Trace-Id": "trace-1",
}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("BACKEND_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("FAKE_AI", "false")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    get_settings.cache_clear()
    yield
    app.dependency_overrides.clear()
    get_settings.cache_clear()


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def use(store: FakeStore):
    app.dependency_overrides[get_recorder] = lambda: LangSmithRecorder(
        store, "nagalge-eval", 5.0, poll_seconds=0
    )


def test_records_run(client):
    store = FakeStore()
    use(store)
    res = client.post(URL, json=BODY, headers=HEADERS)

    assert res.status_code == 200
    assert res.json() == {"url": f"https://smith/r/{RECORD_ID}"}
    assert len(store.created[0]) == 3  # 루트 + 결과 행 2개


def test_same_record_id_twice_makes_one_record(client):
    store = FakeStore()
    use(store)
    first = client.post(URL, json=BODY, headers=HEADERS)
    second = client.post(URL, json=BODY, headers=HEADERS)

    assert first.json() == second.json()
    assert len(store.created) == 1


def test_other_run_with_same_record_id_is_conflict(client):
    use(FakeStore(existing={"companyId": "1", "handoverId": "2", "runId": "60"}))
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 409
    assert res.json()["businessCode"] == "IDEMPOTENCY_CONFLICT"


def test_no_langsmith_key_is_unavailable(client):
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 503
    assert res.json()["businessCode"] == "LANGSMITH_UNAVAILABLE"
    assert res.json()["retryable"] is True


def test_fake_ai_without_key_returns_stable_url(client, monkeypatch):
    monkeypatch.setenv("FAKE_AI", "true")
    get_settings.cache_clear()
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 200
    assert res.json()["url"].endswith(str(RECORD_ID))


def test_requires_service_token(client):
    use(FakeStore())
    res = client.post(URL, json=BODY, headers=HEADERS | {"Authorization": "Bearer x"})
    assert res.status_code == 401
    assert res.json()["businessCode"] == "SERVICE_UNAUTHORIZED"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("recordId",), "not-uuid"),
        (("purpose",), "prod"),
        (("searchMode",), "vector"),
        (("modes",), []),
        (("items", 0, "result"), "pending"),
        (("items", 0, "score"), 6),
        (("items", 0, "evidence", 0, "start_char"), -1),
    ],
)
def test_invalid_body(client, path, value):
    use(FakeStore())
    body = copy.deepcopy(BODY)
    target = body
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 422
    assert res.json()["businessCode"] == "INVALID_REQUEST"


def test_missing_scope_is_scope_required(client):
    use(FakeStore())
    body = {k: v for k, v in BODY.items() if k != "scope"}
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 422
    assert res.json()["businessCode"] == "GRAPH_SCOPE_REQUIRED"
