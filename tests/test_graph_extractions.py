import asyncio
import hmac
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api import dependencies
from app.core.config import get_settings
from app.llm_tasks.graph_extraction.outputs import (
    ModelExtraction,
    ModelFact,
    ModelMetadata,
)
from app.main import app
from app.services import graph_extraction_service as graph_extraction

SECRET = b"graph-extraction-test-key"


@pytest.fixture(autouse=True)
def local_settings(monkeypatch):
    monkeypatch.setenv("FAKE_AI", "true")
    monkeypatch.setenv("BACKEND_SERVICE_TOKEN", "backend-test-token")
    monkeypatch.setenv("GRAPH_EXTRACTION_SCOPE_SECRET", SECRET.decode())
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _headers(*, material_id="3001"):
    claims = f"extract_graph/42/501/{material_id}/test-run/{int(time.time()) + 60}"
    signature = hmac.digest(SECRET, claims.encode(), "sha256").hex()
    return {
        "Authorization": "Bearer backend-test-token",
        "X-Run-Scope": f"{claims}.{signature}",
        "X-Trace-Id": "test-trace",
    }


def _request():
    return {
        "scope": {"companyId": "42", "handoverId": "501"},
        "materialId": "3001",
        "chunks": [
            {"chunkId": "7002", "text": "거래처 단가: 1,200원", "location": "2행"},
            {
                "chunkId": "7003",
                "text": "거래처 단가: 1,200원\n정산 주기: 매월 말일",
                "location": "5행",
            },
        ],
        "questions": [
            {
                "questionId": "801",
                "section": "거래처",
                "name": "거래처 단가",
                "required": True,
            },
            {
                "questionId": "802",
                "section": None,
                "name": "정산 주기",
                "required": True,
            },
            {"questionId": "803", "name": "담당자", "required": True},
        ],
    }


def _call(body, headers=None):
    with TestClient(app) as client:
        return client.post(
            "/internal/v1/graph-extractions",
            json=body,
            headers=_headers() if headers is None else headers,
        )


def test_fake_extraction_returns_input_values_and_cited_chunk_ids():
    response = _call(_request())
    assert response.status_code == 200
    assert response.json() == {
        "facts": [
            {
                "questionId": "801",
                "item": "거래처 단가",
                "value": "1,200원",
                "decidedOn": None,
                "metadata": {},
                "sourceChunkIds": ["7002", "7003"],
            },
            {
                "questionId": "802",
                "item": "정산 주기",
                "value": "매월 말일",
                "decidedOn": None,
                "metadata": {},
                "sourceChunkIds": ["7003"],
            },
        ],
        "aiCalls": [],
    }


def test_empty_chunks_return_no_facts():
    request = _request()
    request["chunks"] = []
    response = _call(request)
    assert response.status_code == 200
    assert response.json() == {"facts": [], "aiCalls": []}


def test_require_internal_service_token_and_scope():
    assert _call(_request(), {}).json()["businessCode"] == "SERVICE_UNAUTHORIZED"
    headers = _headers()
    del headers["X-Run-Scope"]
    response = _call(_request(), headers)
    assert response.status_code == 401
    assert response.json()["businessCode"] == "RUN_SCOPE_INVALID"


def test_signed_scope_must_match_the_requested_material():
    response = _call(_request(), _headers(material_id="3002"))
    assert response.status_code == 403
    assert response.json()["businessCode"] == "GRAPH_SCOPE_MISMATCH"


@pytest.mark.parametrize(
    ("field", "code"),
    [
        ("scope", "GRAPH_SCOPE_REQUIRED"),
        ("duplicate_chunk", "INVALID_REQUEST"),
    ],
)
def test_request_validation(field, code):
    request = _request()
    if field == "scope":
        del request["scope"]
    else:
        request["chunks"].append(request["chunks"][0])
    response = _call(request)
    assert response.status_code == 422
    assert response.json()["businessCode"] == code


def _stub_model(monkeypatch, *, sources, value="1,200원"):
    async def invoke(messages):
        assert "backend-test-token" not in messages[1].content
        assert "test-run" not in messages[1].content
        return {
            "parsed": ModelExtraction(
                facts=[
                    ModelFact(
                        question_id="801",
                        value=value,
                        decided_on=None,
                        metadata=[ModelMetadata(key="counterparty", value="거래처")],
                        source_chunk_ids=sources,
                    )
                ]
            ),
            "raw": AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": 40,
                    "output_tokens": 12,
                    "total_tokens": 52,
                },
            ),
        }

    monkeypatch.setenv("FAKE_AI", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "model-double")
    get_settings.cache_clear()
    monkeypatch.setattr(
        dependencies,
        "get_graph_extraction_model",
        lambda: SimpleNamespace(ainvoke=invoke),
    )


def test_model_path_returns_validated_facts_and_usage(monkeypatch):
    _stub_model(monkeypatch, sources=["7002"])
    response = _call(_request())
    assert response.status_code == 200
    body = response.json()
    assert body["facts"][0]["sourceChunkIds"] == ["7002"]
    assert body["facts"][0]["metadata"] == {"counterparty": "거래처"}
    assert body["aiCalls"][0]["purpose"] == "graph_extraction"
    assert body["aiCalls"][0]["inputTokens"] == 40
    assert body["aiCalls"][0]["traceId"] == "test-trace"


@pytest.mark.parametrize(
    ("sources", "value"),
    [
        (["9999"], "1,200원"),
        (["7002"], "1,500원"),
    ],
)
def test_model_cannot_return_unprovided_sources_or_values(monkeypatch, sources, value):
    _stub_model(monkeypatch, sources=sources, value=value)
    response = _call(_request())
    assert response.status_code == 502
    assert response.json()["businessCode"] == "AI_OUTPUT_INVALID"


def test_추출_전체_시간을_넘기면_504(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_model(monkeypatch, sources=["7002"])

    def expire_immediately(timeout_seconds: float) -> asyncio.Timeout:
        assert timeout_seconds == 115
        return asyncio.timeout(0)

    async def wait_for_model(_messages: object) -> None:
        await asyncio.sleep(0)

    monkeypatch.setattr(
        graph_extraction, "asyncio", SimpleNamespace(timeout=expire_immediately)
    )
    monkeypatch.setattr(
        dependencies,
        "get_graph_extraction_model",
        lambda: SimpleNamespace(ainvoke=wait_for_model),
    )

    response = _call(_request())

    assert response.status_code == 504
    assert response.json()["businessCode"] == "AI_TIMEOUT"
