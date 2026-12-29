"""임베딩 만들기 (IAPI-001) 테스트. OpenAI는 HTTP 단계에서 가짜로 바꾼다."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Iterator

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_embedding_service
from app.core.config import get_settings
from app.main import app
from app.schemas.embedding import EmbeddingInput
from app.services import embedding_service
from app.services.embedding_service import EmbeddingService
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

type OpenAiHandler = Callable[[list[str]], httpx.Response | Awaitable[httpx.Response]]


@pytest.fixture(autouse=True)
def embedding_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("BACKEND_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("FAKE_AI", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    yield
    app.dependency_overrides.clear()
    get_settings.cache_clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


def build_openai_item(
    index: int, first_value: float, dimension: int = EMBEDDING_DIM
) -> dict:
    vector = [first_value] + [0.0] * (dimension - 1)

    return {"object": "embedding", "index": index, "embedding": vector}


def build_openai_response(items: list[dict]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": MODEL,
            "data": items,
            "usage": {"prompt_tokens": 1000, "total_tokens": 1000},
        },
    )


def use_openai_handler(
    handler: OpenAiHandler, timeout_seconds: float = 5.0
) -> list[list[str]]:
    """OpenAI 응답을 handler로 바꾼다. 보낸 글 목록을 돌려준다."""
    sent_texts: list[list[str]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        sent_texts.append(texts)
        response = handler(texts)

        return await response if asyncio.iscoroutine(response) else response

    def build_service() -> EmbeddingService:
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        openai_client = openai.AsyncOpenAI(
            api_key="k", max_retries=0, http_client=http_client
        )

        return EmbeddingService(
            OpenAiBatchEmbedder(openai_client, MODEL),
            timeout_seconds=timeout_seconds,
            usd_per_mtok=0.13,
        )

    app.dependency_overrides[get_embedding_service] = build_service

    return sent_texts


def post_embeddings(
    client: TestClient, body: dict = BODY, headers: dict[str, str] = HEADERS
) -> httpx.Response:
    return client.post(URL, json=body, headers=headers)


def test_제공사가_순서를_바꿔_줘도_요청_순서대로_돌려줌(client: TestClient) -> None:
    sent_texts = use_openai_handler(
        lambda texts: build_openai_response(
            [build_openai_item(1, 0.5), build_openai_item(0, 0.25)]
        )
    )

    response = post_embeddings(client)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"model", "dimension", "vectors", "aiCalls"}
    assert body["model"] == MODEL
    assert body["dimension"] == 3072
    assert [(v["ref"], v["vector"][0]) for v in body["vectors"]] == [
        ("7001", 0.25),
        ("7002", 0.5),
    ]
    assert sent_texts == [["첫 번째 조각", "두 번째 조각"]]


def test_호출_기록에_토큰_수와_비용을_남김(client: TestClient) -> None:
    use_openai_handler(
        lambda texts: build_openai_response(
            [build_openai_item(0, 0.25), build_openai_item(1, 0.5)]
        )
    )

    response = post_embeddings(client)

    (ai_call,) = response.json()["aiCalls"]
    assert ai_call["callRef"] == "embedding:1"
    assert ai_call["purpose"] == "embedding"
    assert ai_call["promptVersion"] == "none"
    assert ai_call["inputTokens"] == 1000
    assert ai_call["costUsd"] == 0.00013
    assert ai_call["traceId"] == "trace-1"


def test_개수_한도를_넘으면_나눠_보내고_순서를_지킴(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(embedding_service, "MAX_BATCH_INPUTS", 2)
    sent_texts = use_openai_handler(
        lambda texts: build_openai_response(
            [build_openai_item(i, float(text)) for i, text in enumerate(texts)]
        )
    )
    inputs = [{"ref": f"r{n}", "text": str(n)} for n in range(5)]

    body = post_embeddings(client, {**BODY, "inputs": inputs}).json()

    assert sent_texts == [["0", "1"], ["2", "3"], ["4"]]
    assert [(v["ref"], v["vector"][0]) for v in body["vectors"]] == [
        (f"r{n}", float(n)) for n in range(5)
    ]
    assert [c["callRef"] for c in body["aiCalls"]] == [
        "embedding:1",
        "embedding:2",
        "embedding:3",
    ]


def test_바이트_한도를_넘으면_나눔(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embedding_service, "MAX_BATCH_BYTES", 6)
    texts = ["가", "나", "다", "아주긴글"]  # 한글 한 글자 = 3바이트
    inputs = [EmbeddingInput(ref=text, text=text) for text in texts]

    batches = list(embedding_service.split_batches(inputs))

    assert [[item.text for item in batch] for batch in batches] == [
        ["가", "나"],
        ["다"],
        ["아주긴글"],
    ]


def test_묶음_하나가_실패하면_요청_전체가_실패(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(embedding_service, "MAX_BATCH_INPUTS", 1)

    def fail_second_batch(texts: list[str]) -> httpx.Response:
        if texts == ["첫 번째 조각"]:
            return build_openai_response([build_openai_item(0, 1.0)])

        return httpx.Response(500, json={})

    use_openai_handler(fail_second_batch)

    response = post_embeddings(client)

    assert response.status_code == 503
    assert "vectors" not in response.json()


@pytest.mark.parametrize(
    "items",
    [
        pytest.param([], id="빈_목록"),
        pytest.param([build_openai_item(0, 1.0)], id="하나_모자람"),
        pytest.param(
            [build_openai_item(0, 1.0), build_openai_item(0, 1.0)], id="번호_겹침"
        ),
        pytest.param(
            [build_openai_item(0, 1.0), build_openai_item(1, 1.0, dimension=1536)],
            id="차원_다름",
        ),
    ],
)
def test_제공사_응답이_틀리면_502(client: TestClient, items: list[dict]) -> None:
    use_openai_handler(lambda texts: build_openai_response(items))

    response = post_embeddings(client)

    assert response.status_code == 502
    assert response.json()["businessCode"] == "AI_OUTPUT_INVALID"
    assert response.json()["retryable"] is True


@pytest.mark.parametrize(
    ("provider_status", "status_code", "business_code", "is_retryable"),
    [
        (429, 503, "AI_PROVIDER_LIMIT", True),
        (500, 503, "AI_UNAVAILABLE", True),
        (401, 503, "AI_PROVIDER_UNCONFIGURED", False),
        (400, 500, "INTERNAL", False),
    ],
)
def test_제공사_오류는_재시도하지_않고_오류_코드로_바꿈(
    client: TestClient,
    provider_status: int,
    status_code: int,
    business_code: str,
    is_retryable: bool,
) -> None:
    sent_texts = use_openai_handler(
        lambda texts: httpx.Response(provider_status, json={"error": {"message": "x"}})
    )

    response = post_embeddings(client)

    assert response.status_code == status_code
    assert response.json()["businessCode"] == business_code
    assert response.json()["retryable"] is is_retryable
    assert len(sent_texts) == 1


def test_전체_시간_제한을_넘으면_504(client: TestClient) -> None:
    async def never_respond() -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    use_openai_handler(lambda texts: never_respond(), timeout_seconds=0.05)

    response = post_embeddings(client)

    assert response.status_code == 504
    assert response.json()["businessCode"] == "AI_TIMEOUT"


def test_제공사가_시간_안에_답하지_않으면_504(client: TestClient) -> None:
    def raise_read_timeout(texts: list[str]) -> httpx.Response:
        raise httpx.ReadTimeout("x")

    use_openai_handler(raise_read_timeout)

    response = post_embeddings(client)

    assert response.status_code == 504
    assert response.json()["businessCode"] == "AI_TIMEOUT"


@pytest.mark.parametrize(
    ("provider_response", "logged_result"),
    [
        pytest.param(
            build_openai_response(
                [build_openai_item(0, 1.0), build_openai_item(1, 1.0)]
            ),
            "success",
            id="성공",
        ),
        pytest.param(httpx.Response(500, json={}), "AI_UNAVAILABLE", id="실패"),
    ],
)
def test_로그에_글과_토큰을_남기지_않음(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    provider_response: httpx.Response,
    logged_result: str,
) -> None:
    caplog.set_level(logging.INFO)
    use_openai_handler(lambda texts: provider_response)

    post_embeddings(client)

    assert '"ref": "7001", "chars": 7, "sha256"' in caplog.text
    assert logged_result in caplog.text
    assert "번째 조각" not in caplog.text
    assert "scope-secret" not in caplog.text


def test_가짜_모드는_키가_없어도_200(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AI", "true")
    get_settings.cache_clear()

    response = post_embeddings(client)

    assert response.status_code == 200
    assert response.json()["model"] == "fake-embedding"
    assert [len(v["vector"]) for v in response.json()["vectors"]] == [3072, 3072]


def test_키가_없으면_503(client: TestClient) -> None:
    response = post_embeddings(client)

    assert response.status_code == 503
    assert response.json()["businessCode"] == "AI_PROVIDER_UNCONFIGURED"


def test_키가_없어도_본문이_틀리면_422(client: TestClient) -> None:
    response = post_embeddings(client, {**BODY, "inputs": []})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("missing_header", "business_code"),
    [
        ("Authorization", "SERVICE_UNAUTHORIZED"),
        ("X-Run-Scope", "RUN_SCOPE_INVALID"),
    ],
)
def test_인증_헤더가_없으면_401(
    client: TestClient, missing_header: str, business_code: str
) -> None:
    headers = {k: v for k, v in HEADERS.items() if k != missing_header}

    response = post_embeddings(client, headers=headers)

    assert response.status_code == 401
    assert response.json()["businessCode"] == business_code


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
def test_요청_본문이_틀리면_422(
    client: TestClient, change: dict, field: str, reason: str
) -> None:
    response = post_embeddings(client, {**BODY, **change})

    assert response.status_code == 422
    assert response.json()["businessCode"] == "INVALID_REQUEST"
    assert response.json()["errors"] == [{"field": field, "reason": reason}]


def test_회사와_건_범위가_없으면_422(client: TestClient) -> None:
    body = {k: v for k, v in BODY.items() if k != "scope"}

    response = post_embeddings(client, body)

    assert response.status_code == 422
    assert response.json()["businessCode"] == "GRAPH_SCOPE_REQUIRED"
