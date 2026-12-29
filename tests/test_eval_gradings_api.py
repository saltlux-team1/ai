"""IAPI-009 POST /internal/v1/eval-gradings API 테스트."""

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_grader
from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.main import app
from app.services.eval_grading_service import LlmGrader
from tests.test_eval_grading_service import GOOD, StubChat

URL = "/internal/v1/eval-gradings"
TOKEN = "test-backend-token"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "X-Run-Scope": "scope",
    "X-Trace-Id": "trace-1",
}
BODY = {
    "scope": {"companyId": "1", "handoverId": "2"},
    "runId": "61",
    "resultId": "9001",
    "question": "월말 정산은 누가 하나요?",
    "expectedAnswer": "재무팀 김 대리가 매달 25일에 합니다.",
    "requiredFacts": ["재무팀 김 대리", "매달 25일"],
    "optionalFacts": ["ERP 정산 메뉴"],
    "answer": "재무팀 김 대리가 매달 25일에 합니다.",
}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("BACKEND_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("FAKE_AI", "false")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    yield
    app.dependency_overrides.clear()
    get_settings.cache_clear()


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def use(chat: StubChat):
    app.dependency_overrides[get_grader] = lambda: LlmGrader(chat, 2, 0)


def test_grades_answer(client):
    use(StubChat(GOOD))
    res = client.post(URL, json=BODY, headers=HEADERS)

    assert res.status_code == 200
    body = res.json()
    assert body["score"] == 3
    assert body["factJudgements"] == [
        {"kind": "required", "fact": "재무팀 김 대리", "verdict": "correct"},
        {"kind": "required", "fact": "매달 25일", "verdict": "wrong"},
        {"kind": "optional", "fact": "ERP 정산 메뉴", "verdict": "missing"},
    ]
    assert body["aiCalls"][0]["callRef"] == "eval-grading:9001:1"
    assert body["aiCalls"][0]["traceId"] == "trace-1"


def test_fake_ai_grades_without_key(client, monkeypatch):
    monkeypatch.setenv("FAKE_AI", "true")
    get_settings.cache_clear()
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 200
    assert res.json()["score"] == 5
    assert res.json()["aiCalls"] == []


def test_no_provider_key_is_unconfigured(client):
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == 503
    assert res.json()["businessCode"] == "AI_PROVIDER_UNCONFIGURED"
    assert res.json()["retryable"] is False


@pytest.mark.parametrize(
    ("headers", "code"),
    [
        ({**HEADERS, "Authorization": "Bearer wrong"}, "SERVICE_UNAUTHORIZED"),
        (
            {k: v for k, v in HEADERS.items() if k != "Authorization"},
            "SERVICE_UNAUTHORIZED",
        ),
        ({k: v for k, v in HEADERS.items() if k != "X-Run-Scope"}, "RUN_SCOPE_INVALID"),
    ],
)
def test_auth(client, headers, code):
    use(StubChat(GOOD))
    res = client.post(URL, json=BODY, headers=headers)
    assert res.status_code == 401
    assert res.json()["businessCode"] == code


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"requiredFacts": []}, "requiredFacts"),
        ({"requiredFacts": ["  "]}, "requiredFacts.0"),
        ({"answer": " "}, "answer"),
        ({"runId": "0"}, "runId"),
        ({"extra": 1}, "extra"),
    ],
)
def test_invalid_body(client, change, field):
    use(StubChat(GOOD))
    res = client.post(URL, json={**BODY, **change}, headers=HEADERS)
    assert res.status_code == 422
    assert res.json()["businessCode"] == "INVALID_REQUEST"
    assert field in [e["field"] for e in res.json()["errors"]]


def test_missing_scope_is_graph_scope_required(client):
    use(StubChat(GOOD))
    body = {k: v for k, v in BODY.items() if k != "scope"}
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 422
    assert res.json()["businessCode"] == "GRAPH_SCOPE_REQUIRED"


@pytest.mark.parametrize(
    ("replies", "status", "code"),
    [
        ([None, None], 502, "AI_OUTPUT_INVALID"),
        ([AiServerError(ErrorCode.AI_PROVIDER_LIMIT)] * 2, 503, "AI_PROVIDER_LIMIT"),
        ([AiServerError(ErrorCode.AI_TIMEOUT)] * 2, 504, "AI_TIMEOUT"),
    ],
)
def test_provider_failures(client, replies, status, code):
    use(StubChat(*replies))
    res = client.post(URL, json=BODY, headers=HEADERS)
    assert res.status_code == status
    assert res.json()["businessCode"] == code
    assert res.json()["traceId"] == "trace-1"
    assert res.json()["retryable"] is True
