"""POST /internal/v1/eval-records API 테스트 (IAPI-010)."""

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


def test_실행을_기록하면_주소를_준다(client):
    store = FakeStore()
    use(store)
    res = client.post(URL, json=BODY, headers=HEADERS)

    assert res.status_code == 200
    assert res.json() == {"url": f"https://smith/r/{RECORD_ID}"}
    assert len(store.created[0]) == 3  # 루트 + 결과 행 2개


def test_같은_recordId면_기록은_하나(client):
    store = FakeStore()
    use(store)
    first = client.post(URL, json=BODY, headers=HEADERS)
    second = client.post(URL, json=BODY, headers=HEADERS)

    assert first.json() == second.json()
    assert len(store.created) == 1


def test_다른_실행의_recordId면_409(client):
    use(FakeStore(existing={"companyId": "1", "handoverId": "2", "runId": "60"}))
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 409
    assert res.json()["businessCode"] == "IDEMPOTENCY_CONFLICT"


def test_LangSmith_키가_없으면_503(client):
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 503
    assert res.json()["businessCode"] == "LANGSMITH_UNAVAILABLE"
    assert res.json()["retryable"] is True


def test_가짜_모드면_키_없이_같은_주소(client, monkeypatch):
    monkeypatch.setenv("FAKE_AI", "true")
    get_settings.cache_clear()
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 200
    assert res.json()["url"].endswith(str(RECORD_ID))


def test_서비스_토큰이_틀리면_401(client):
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
def test_본문이_틀리면_422(client, path, value):
    use(FakeStore())
    body = copy.deepcopy(BODY)
    target = body
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 422
    assert res.json()["businessCode"] == "INVALID_REQUEST"


def test_위치가_없는_검색_근거도_순위_자리에_받는다(client):
    use(FakeStore())
    body = copy.deepcopy(BODY)
    body["items"][0]["evidence"].insert(
        0, {"doc_id": None, "start_char": None, "end_char": None}
    )
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 200


def test_범위가_없으면_GRAPH_SCOPE_REQUIRED(client):
    use(FakeStore())
    body = {k: v for k, v in BODY.items() if k != "scope"}
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 422
    assert res.json()["businessCode"] == "GRAPH_SCOPE_REQUIRED"
