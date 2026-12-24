"""IAPI-001 POST /internal/v1/embeddings 테스트. OpenAI는 HTTP 단계에서 가짜로 바꾼다."""

import asyncio
import json
import logging

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.schemas.embedding import EmbeddingInput
from app.services import embedding as service
from app.services.embedding import EmbeddingService, get_embedding_service
from app.shared.embedding import EMBEDDING_DIM, OpenAiBatchEmbedder

URL = "/internal/v1/embeddings"
TOKEN = "test-backend-token"
MODEL = "text-embedding-3-large"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "X-Run-Scope": "scope-secret",
    "X-Trace-Id": "trace-1",
}
BODY = {
    "scope": {"companyId": "1", "handoverId": "2"},
    "purpose": "material_index",
    "inputs": [
        {"ref": "7001", "text": "첫 번째 조각"},
        {"ref": "7002", "text": "두 번째 조각"},
    ],
}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("BACKEND_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("FAKE_AI", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    yield
    app.dependency_overrides.clear()
    get_settings.cache_clear()


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def vector(first: float, dim: int = EMBEDDING_DIM) -> list[float]:
    return [first] + [0.0] * (dim - 1)


def ok(data: list[dict], tokens: int = 1000) -> httpx.Response:
    usage = {"prompt_tokens": tokens, "total_tokens": tokens}
    return httpx.Response(
        200, json={"object": "list", "model": MODEL, "data": data, "usage": usage}
    )


def item(index: int, first: float, dim: int = EMBEDDING_DIM) -> dict:
    return {"object": "embedding", "index": index, "embedding": vector(first, dim)}


def use(handler, timeout: float = 5.0) -> list[list[str]]:
    """OpenAI 응답을 handler로 바꾼다. 보낸 글 목록을 돌려준다."""
    sent: list[list[str]] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        sent.append(texts)
        res = handler(texts)
        return await res if asyncio.iscoroutine(res) else res

    def build() -> EmbeddingService:
        http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        sdk = openai.AsyncOpenAI(api_key="k", max_retries=0, http_client=http)
        return EmbeddingService(
            OpenAiBatchEmbedder(sdk, MODEL), timeout_seconds=timeout, usd_per_mtok=0.13
        )

    app.dependency_overrides[get_embedding_service] = build
    return sent


def post(client, body=BODY, headers=HEADERS):
    return client.post(URL, json=body, headers=headers)


def test_returns_vectors_by_ref(client):
    # 제공사가 순서를 바꿔 줘도 index로 맞춘다
    sent = use(lambda texts: ok([item(1, 0.5), item(0, 0.25)]))
    res = post(client)

    assert res.status_code == 200
    body = res.json()
    assert set(body) == {"model", "dimension", "vectors", "aiCalls"}
    assert body["model"] == MODEL
    assert body["dimension"] == 3072
    assert [(v["ref"], v["vector"][0]) for v in body["vectors"]] == [
        ("7001", 0.25),
        ("7002", 0.5),
    ]
    assert sent == [["첫 번째 조각", "두 번째 조각"]]
    (call,) = body["aiCalls"]
    assert call["callRef"] == "embedding:1"
    assert call["purpose"] == "embedding"
    assert call["promptVersion"] == "none"
    assert call["inputTokens"] == 1000
    assert call["costUsd"] == 0.00013
    assert call["traceId"] == "trace-1"


def test_splits_large_request_and_keeps_order(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_BATCH_INPUTS", 2)
    sent = use(lambda texts: ok([item(i, float(t)) for i, t in enumerate(texts)]))
    inputs = [{"ref": f"r{n}", "text": str(n)} for n in range(5)]
    body = post(client, {**BODY, "inputs": inputs}).json()

    assert sent == [["0", "1"], ["2", "3"], ["4"]]
    assert [(v["ref"], v["vector"][0]) for v in body["vectors"]] == [
        (f"r{n}", float(n)) for n in range(5)
    ]
    assert [c["callRef"] for c in body["aiCalls"]] == [
        "embedding:1",
        "embedding:2",
        "embedding:3",
    ]


def test_split_by_bytes(monkeypatch):
    monkeypatch.setattr(service, "MAX_BATCH_BYTES", 6)
    texts = ["가", "나", "다", "아주긴글"]  # 한글 한 글자 = 3바이트
    inputs = [EmbeddingInput(ref=t, text=t) for t in texts]
    batches = [[i.text for i in b] for b in service.split_batches(inputs)]
    assert batches == [["가", "나"], ["다"], ["아주긴글"]]


def test_one_failed_batch_fails_whole_request(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_BATCH_INPUTS", 1)
    use(
        lambda texts: (
            ok([item(0, 1.0)])
            if texts == ["첫 번째 조각"]
            else httpx.Response(500, json={})
        )
    )
    res = post(client)
    assert res.status_code == 503
    assert "vectors" not in res.json()


@pytest.mark.parametrize(
    "data",
    [
        [],
        [item(0, 1.0)],  # 하나 모자람
        [item(0, 1.0), item(0, 1.0)],  # 번호 겹침
        [item(0, 1.0), item(1, 1.0, dim=1536)],  # 차원 다름
    ],
)
def test_bad_output(client, data):
    use(lambda texts: ok(data))
    res = post(client)
    assert res.status_code == 502
    assert res.json()["businessCode"] == "AI_OUTPUT_INVALID"
    assert res.json()["retryable"] is True


@pytest.mark.parametrize(
    ("status", "http_status", "code", "retryable"),
    [
        (429, 503, "AI_PROVIDER_LIMIT", True),
        (500, 503, "AI_UNAVAILABLE", True),
        (401, 503, "AI_PROVIDER_UNCONFIGURED", False),
        (400, 500, "INTERNAL", False),
    ],
)
def test_provider_errors_are_not_retried(client, status, http_status, code, retryable):
    sent = use(lambda texts: httpx.Response(status, json={"error": {"message": "x"}}))
    res = post(client)
    assert res.status_code == http_status
    assert res.json()["businessCode"] == code
    assert res.json()["retryable"] is retryable
    assert len(sent) == 1


def test_total_timeout(client):
    async def slow():
        await asyncio.sleep(5)

    use(lambda texts: slow(), timeout=0.05)
    res = post(client)
    assert res.status_code == 504
    assert res.json()["businessCode"] == "AI_TIMEOUT"


def test_provider_timeout(client):
    def timeout(texts):
        raise httpx.ReadTimeout("x")

    use(timeout)
    assert post(client).json()["businessCode"] == "AI_TIMEOUT"


@pytest.mark.parametrize("status", [200, 500])
def test_log_has_metadata_but_no_text(client, caplog, status):
    caplog.set_level(logging.INFO)
    use(
        lambda texts: (
            ok([item(0, 1.0), item(1, 1.0)])
            if status == 200
            else httpx.Response(500, json={})
        )
    )
    post(client)
    assert '"ref": "7001", "chars": 7, "sha256"' in caplog.text
    assert ("success" if status == 200 else "AI_UNAVAILABLE") in caplog.text
    assert "번째 조각" not in caplog.text
    assert "scope-secret" not in caplog.text


def test_fake_ai_works_without_key(client, monkeypatch):
    monkeypatch.setenv("FAKE_AI", "true")
    get_settings.cache_clear()
    res = post(client)
    assert res.status_code == 200
    assert res.json()["model"] == "fake-embedding"
    assert [len(v["vector"]) for v in res.json()["vectors"]] == [3072, 3072]


def test_no_key_is_unconfigured_but_body_is_checked_first(client):
    res = post(client)
    assert res.status_code == 503
    assert res.json()["businessCode"] == "AI_PROVIDER_UNCONFIGURED"
    assert post(client, {**BODY, "inputs": []}).status_code == 422


@pytest.mark.parametrize(
    ("header", "code"),
    [
        ("Authorization", "SERVICE_UNAUTHORIZED"),
        ("X-Run-Scope", "RUN_SCOPE_INVALID"),
    ],
)
def test_auth(client, header, code):
    headers = {k: v for k, v in HEADERS.items() if k != header}
    res = post(client, headers=headers)
    assert res.status_code == 401
    assert res.json()["businessCode"] == code


@pytest.mark.parametrize(
    ("change", "field", "reason"),
    [
        ({"purpose": "other"}, "purpose", "enum"),
        ({"inputs": []}, "inputs", "too_short"),
        (
            {"inputs": [{"ref": "1", "text": " \n"}]},
            "inputs.0.text",
            "string_pattern_mismatch",
        ),
        (
            {"inputs": [{"ref": "1", "text": "a"}, {"ref": "1", "text": "b"}]},
            "inputs",
            "duplicate_ref",
        ),
        ({"extra": 1}, "extra", "extra_forbidden"),
    ],
)
def test_invalid_body(client, change, field, reason):
    res = post(client, {**BODY, **change})
    assert res.status_code == 422
    assert res.json()["businessCode"] == "INVALID_REQUEST"
    assert res.json()["errors"] == [{"field": field, "reason": reason}]


def test_missing_scope(client):
    res = post(client, {k: v for k, v in BODY.items() if k != "scope"})
    assert res.status_code == 422
    assert res.json()["businessCode"] == "GRAPH_SCOPE_REQUIRED"
