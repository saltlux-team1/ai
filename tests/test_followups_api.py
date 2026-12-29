"""IAPI-005 라우트: 요청 검증, 설정 누락, 실제 검색과 모델 연결."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from pydantic import SecretStr

from app.agents.alphabot.fakes import FakeAlphaModel, to_json_message
from app.core.config import Settings
from app.core.security import InternalCall, require_backend_call
from app.main import app
from tests.alphabot_helpers import ANSWER

URL = "/internal/v1/followups"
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
    defaults = {"fake_ai": True, "iapi_012_smoke": False, "openai_api_key": None}
    settings = Settings(_env_file=None, **{**defaults, **values})
    monkeypatch.setattr("app.api.dependencies.get_settings", lambda: settings)


def use_spring(monkeypatch, handler):
    """Spring 자리에 handler를 넣는다. 네트워크로 나가지 않는다."""

    def create_client() -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url="http://spring.test", transport=httpx.MockTransport(handler)
        )

    monkeypatch.setattr("app.api.dependencies.get_backend_http", create_client)


@pytest.fixture(autouse=True)
def no_external_calls(monkeypatch):
    """기본은 가짜 모드. 실제 LLM이나 Spring 검색을 부르면 테스트가 실패한다."""

    def blocked(*args, **kwargs):
        raise AssertionError("테스트에서 외부 호출을 하면 안 됩니다")

    use_settings(monkeypatch)
    use_spring(monkeypatch, blocked)
    monkeypatch.setattr("app.api.dependencies.get_alpha_chat_model", blocked)


def capture_searches(monkeypatch, candidates: list[dict]) -> list[httpx.Request]:
    """IAPI-012 대신 정해 둔 근거를 돌려주고, 받은 요청을 모은다."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)

        return httpx.Response(200, json={"candidates": candidates})

    use_spring(monkeypatch, respond)

    return requests


class AnsweringChatModel:
    """LangChain 채팅 모델 자리에 넣는 가짜. 검색 뒤에는 E1로 답한다."""

    def __init__(self, tool_choice: str | None = None) -> None:
        self.tool_choice = tool_choice
        self.fake = FakeAlphaModel()

    def bind_tools(self, tools, *, tool_choice, parallel_tool_calls):
        return AnsweringChatModel(tool_choice)

    async def ainvoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return to_json_message({**ANSWER, "answer": "단가는 개당 500원이다."})
        if self.tool_choice:
            return await self.fake.answer(messages, tool_choice=self.tool_choice)
        if "작성 항목:" in messages[-1].content:
            return await self.fake.select_related(messages)

        return await self.fake.write_question(messages)


def post(body: dict):
    app.dependency_overrides[require_backend_call] = lambda: InternalCall(
        run_scope="test-scope", trace_id="trace-1"
    )
    try:
        return TestClient(app).post(URL, json=body, headers={"X-Trace-Id": "trace-1"})
    finally:
        app.dependency_overrides.clear()


def test_근거가_없는_빈_항목은_질문_필드만_돌려줌():
    response = post({"scope": SCOPE, "emptyItems": [EMPTY], "rejectionReason": None})

    assert response.status_code == 200
    body = response.json()
    # Spring FollowupAiClient가 X-Run-Scope에 서명하는 실행 ID와 같아야 한다
    assert body["conversationId"] == "run-followup-501-trace-1"
    assert body["results"] == [
        {
            "workItemId": "9003",
            "action": "ask",
            "question": "거래처 단가에 대해 알려 주시겠어요?",
        }
    ]
    calls = [(call["callRef"], call["promptVersion"]) for call in body["aiCalls"]]
    assert calls == [
        ("9003-c1", "answer-1"),
        ("9003-c2", "answer-1"),
        ("9003-c3", "question-1"),
    ]
    assert {call["purpose"] for call in body["aiCalls"]} == {"followup"}
    assert [call["callRef"] for call in body["toolCalls"]] == ["9003-c1"]


def test_반려면_빈_항목이_없어도_관련된_작성_항목을_질문함():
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
        {
            "workItemId": "9001",
            "action": "ask",
            "question": "월말 정산 순서에 대해 알려 주시겠어요?",
        }
    ]


def test_반려_사유_없이_작성_항목이_오면_422():
    response = post(
        {
            "scope": SCOPE,
            "emptyItems": [],
            "rejectionReason": None,
            "filledItems": [FILLED],
        }
    )

    assert response.status_code == 422
    body = response.json()
    assert body["businessCode"] == "INVALID_REQUEST"
    assert body["errors"] == [
        {"field": "filledItems", "reason": "rejection_reason_missing"}
    ]
    assert "월말" not in response.text  # 입력값은 응답에 넣지 않는다


def test_같은_항목이_빈_항목과_작성_항목에_모두_있으면_422():
    response = post(
        {
            "scope": SCOPE,
            "emptyItems": [
                {"workItemId": "9001", "questionId": "803", "name": "월말 정산 순서"}
            ],
            "rejectionReason": "사유",
            "filledItems": [FILLED],
        }
    )

    assert response.status_code == 422
    assert response.json()["errors"] == [
        {"field": "filledItems.0.workItemId", "reason": "duplicate"}
    ]


def test_반려_사유_필드가_없으면_422():
    response = post({"scope": SCOPE, "emptyItems": []})

    assert response.status_code == 422
    assert response.json()["businessCode"] == "INVALID_REQUEST"


def test_OpenAI_키가_없으면_503(monkeypatch):
    use_settings(
        monkeypatch, fake_ai=False, ai_service_token=SecretStr("test-only-token")
    )

    response = post({"scope": SCOPE, "emptyItems": [EMPTY], "rejectionReason": None})

    assert response.status_code == 503
    assert response.json()["businessCode"] == "AI_PROVIDER_UNCONFIGURED"
    assert response.json()["retryable"] is False


def test_요청이_모순이면_키가_없어도_422가_먼저_나감(monkeypatch):
    use_settings(monkeypatch, fake_ai=False)

    response = post(
        {
            "scope": SCOPE,
            "emptyItems": [],
            "rejectionReason": None,
            "filledItems": [FILLED],
        }
    )

    assert response.status_code == 422


def test_실제_모드는_검색과_모델을_모두_연결함(monkeypatch):
    use_settings(
        monkeypatch,
        fake_ai=False,
        openai_api_key=SecretStr("test-only-key"),
        ai_service_token=SecretStr("test-only-token"),
    )
    monkeypatch.setattr(
        "app.api.dependencies.get_alpha_chat_model", lambda: AnsweringChatModel()
    )
    candidate = {
        "evidence": {"kind": "chunk", "id": "7002"},
        "text": "단가는 개당 500원",
        "source": {"date": "2026-12-01"},
    }
    requests = capture_searches(monkeypatch, [candidate])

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
        {
            "workItemId": "9001",
            "action": "ask",
            "question": "월말 정산 순서에 대해 알려 주시겠어요?",
        },
    ]
    assert len(requests) == 2
    for request in requests:
        assert str(request.url) == "http://spring.test/internal/v1/evidence-searches"
        assert request.headers["X-Run-Scope"] == "test-scope"
        assert request.headers["X-Trace-Id"] == "trace-1"
        body = json.loads(request.content)
        assert body["scope"] == SCOPE
        assert body["conversationId"] == response.json()["conversationId"]
        assert len(body["queryVector"]) == 3072


def test_스모크_모드는_실제_모델_없이_검색만_호출함(monkeypatch):
    use_settings(
        monkeypatch, iapi_012_smoke=True, ai_service_token=SecretStr("test-only-token")
    )
    requests = capture_searches(monkeypatch, [])

    response = post({"scope": SCOPE, "emptyItems": [EMPTY], "rejectionReason": None})

    assert response.status_code == 200
    assert response.json()["results"][0]["action"] == "ask"
    query_texts = [json.loads(request.content)["queryText"] for request in requests]
    assert query_texts == ["거래처 단가"]
