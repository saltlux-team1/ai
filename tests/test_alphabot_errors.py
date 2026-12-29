"""알파봇 두 API(IAPI-004, IAPI-005)의 인증 실패, 외부 장애, 시간 초과."""

import asyncio
from collections.abc import Callable, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.agents.alphabot.context import AlphaDeps
from app.agents.alphabot.fakes import FakeAlphaModel, FakeEvidenceSearcher
from app.agents.alphabot.llm import ChatAlphaModel
from app.api import dependencies
from app.core.config import Settings
from app.main import app

HEADERS = {
    "Authorization": "Bearer test-only-token",
    "X-Run-Scope": "test-scope",
    "X-Trace-Id": "trace-1",
}
SCOPE = {"companyId": "11", "handoverId": "501"}
DRAFT = (
    "/internal/v1/drafts",
    {
        "scope": SCOPE,
        "questions": [
            {"questionId": "801", "section": "거래처", "name": "단가", "required": True}
        ],
        "confirmedValues": [],
    },
)
FOLLOWUP = (
    "/internal/v1/followups",
    {
        "scope": SCOPE,
        "emptyItems": [{"workItemId": "9003", "questionId": "805", "name": "단가"}],
        "rejectionReason": None,
    },
)
both_apis = pytest.mark.parametrize(
    ("url", "body"), [DRAFT, FOLLOWUP], ids=["초안", "보완_질문"]
)


class HangingModel(FakeAlphaModel):
    """끝나지 않는 모델. 전체 시간 제한만이 멈출 수 있다."""

    async def answer(self, messages, *, tool_choice):
        await asyncio.Event().wait()


@pytest.fixture(autouse=True)
def settings(monkeypatch) -> Iterator[Settings]:
    """.env를 읽지 않는 설정."""
    test_settings = Settings(
        _env_file=None,
        backend_service_token=SecretStr("test-only-token"),
        openai_api_key=SecretStr("test-only-key"),
    )
    for module in (
        "app.core.security",
        "app.api.dependencies",
        "app.services.draft_service",
        "app.services.followup_service",
    ):
        monkeypatch.setattr(f"{module}.get_settings", lambda: test_settings)
    yield test_settings
    app.dependency_overrides.clear()


def use_model(model) -> None:
    app.dependency_overrides[dependencies.get_alpha_deps] = lambda: AlphaDeps(
        model=model, evidence=FakeEvidenceSearcher()
    )


def use_openai(monkeypatch, respond: Callable[[httpx.Request], httpx.Response]):
    """실제 조립 코드로 만든 모델의 네트워크만 바꾸고, 나간 요청을 모은다."""
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)

        return respond(request)

    def create_chat_model(**options) -> ChatOpenAI:
        http = httpx.AsyncClient(transport=httpx.MockTransport(record))

        return ChatOpenAI(**options, http_async_client=http)

    monkeypatch.setattr(dependencies, "ChatOpenAI", create_chat_model)
    # 다른 테스트와 모델을 나눠 쓰지 않게 @cache를 거치지 않고 만든다
    use_model(ChatAlphaModel(dependencies.get_alpha_chat_model.__wrapped__()))

    return requests


@both_apis
@pytest.mark.parametrize("token", [None, "Bearer wrong-token"])
def test_서비스_토큰이_없거나_틀리면_401(url, body, token):
    use_model(FakeAlphaModel())
    headers = {name: HEADERS[name] for name in ("X-Run-Scope", "X-Trace-Id")}
    if token:
        headers["Authorization"] = token

    response = TestClient(app).post(url, json=body, headers=headers)

    assert response.status_code == 401
    assert response.json()["businessCode"] == "SERVICE_UNAUTHORIZED"


@both_apis
@pytest.mark.parametrize(
    ("provider_status", "status", "code", "retryable"),
    [
        (500, 503, "AI_UNAVAILABLE", True),
        (429, 503, "AI_PROVIDER_LIMIT", True),
        (401, 503, "AI_PROVIDER_UNCONFIGURED", False),
        (400, 500, "INTERNAL", False),
    ],
)
def test_OpenAI가_실패하면_다시_부르지_않고_명세_오류로_답함(
    monkeypatch, url, body, provider_status, status, code, retryable
):
    requests = use_openai(
        monkeypatch,
        lambda request: httpx.Response(
            provider_status, json={"error": {"message": "provider-detail"}}
        ),
    )

    response = TestClient(app).post(url, json=body, headers=HEADERS)

    assert response.status_code == status
    assert response.json()["businessCode"] == code
    assert response.json()["retryable"] is retryable
    assert "provider-detail" not in response.text
    # 재시도는 Spring 작업이 한다. 여기서도 하면 곱해진다
    assert len(requests) == 1


@both_apis
def test_OpenAI에_연결하지_못하면_503(monkeypatch, url, body):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    requests = use_openai(monkeypatch, refuse)

    response = TestClient(app).post(url, json=body, headers=HEADERS)

    assert response.status_code == 503
    assert response.json()["businessCode"] == "AI_UNAVAILABLE"
    assert len(requests) == 1


@both_apis
def test_모델_호출_하나가_시간을_넘기면_504(monkeypatch, url, body):
    def time_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    requests = use_openai(monkeypatch, time_out)

    response = TestClient(app).post(url, json=body, headers=HEADERS)

    assert response.status_code == 504
    assert response.json()["businessCode"] == "AI_TIMEOUT"
    assert len(requests) == 1


@both_apis
def test_요청_전체가_시간을_넘기면_504(settings, url, body):
    settings.alpha_timeout_seconds = 0.01
    use_model(HangingModel())

    response = TestClient(app).post(url, json=body, headers=HEADERS)

    assert response.status_code == 504
    assert response.json()["businessCode"] == "AI_TIMEOUT"
    assert response.json()["retryable"] is True
