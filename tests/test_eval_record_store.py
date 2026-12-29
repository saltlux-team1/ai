"""LangSmith SDK로 평가 기록을 찾고 만드는 부분 테스트 (IAPI-010). SDK 클라이언트만 가짜로 바꾼다."""

import asyncio
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from langsmith import _exceptions as api_errors

from app.core.config import Settings
from app.core.exceptions import AiServerError, ErrorCode
from app.services.eval_record_service import LangSmithStore

RECORD_ID = UUID("0f8b2c1e-4a8e-4c1f-9d55-2b6f8e1a7c30")
PROJECT_ID = "11111111-1111-4111-8111-111111111111"


class FakeLangSmithClient:
    """runs, sessions 리소스와 일괄 전송만 흉내 낸다."""

    def __init__(self) -> None:
        self.runs = self
        self.sessions = self
        self.project_names: list[str] = []
        self.sent: list[list[dict]] = []
        self.run_metadata: dict | None = None
        self.run_error: Exception | None = None
        self.run_url: str | None = "https://smith/r/1"

    async def create_v2(self, *, type: str, name: str, upsert: bool):
        self.project_names.append(name)

        return SimpleNamespace(id=PROJECT_ID)

    async def retrieve(self, run_id: str, *, project_id: str, selects: list[str]):
        if self.run_error:
            raise self.run_error

        return SimpleNamespace(metadata=self.run_metadata)

    async def get_url(self, run_id: str, *, project_id: str, trace_id: str):
        return SimpleNamespace(url=self.run_url)

    def batch_ingest_runs(self, *, create: list[dict]) -> None:
        self.sent.append(create)


@pytest.fixture
def client() -> FakeLangSmithClient:
    return FakeLangSmithClient()


@pytest.fixture
def store(client: FakeLangSmithClient) -> LangSmithStore:
    store = LangSmithStore(Settings(_env_file=None, langsmith_api_key="key"))
    store._client = client

    return store


def test_기록이_있으면_metadata와_주소를_준다(store, client):
    client.run_metadata = {"runId": "61"}

    record = asyncio.run(store.find(RECORD_ID))

    assert record.metadata == {"runId": "61"}
    assert record.url == "https://smith/r/1"


def test_기록이_없으면_None(store, client):
    request = httpx.Request("GET", "https://smith")
    client.run_error = api_errors.NotFoundError(
        "not found", response=httpx.Response(404, request=request), body=None
    )

    assert asyncio.run(store.find(RECORD_ID)) is None


def test_조회가_실패하면_LANGSMITH_UNAVAILABLE(store, client):
    client.run_error = RuntimeError("down")

    with pytest.raises(AiServerError) as error:
        asyncio.run(store.find(RECORD_ID))

    assert error.value.code is ErrorCode.LANGSMITH_UNAVAILABLE


def test_기록_주소가_비어_있으면_LANGSMITH_UNAVAILABLE(store, client):
    client.run_url = None

    with pytest.raises(AiServerError) as error:
        asyncio.run(store.find(RECORD_ID))

    assert error.value.code is ErrorCode.LANGSMITH_UNAVAILABLE


def test_프로젝트는_한_번만_찾는다(store, client):
    async def find_twice() -> None:
        await store.find(RECORD_ID)
        await store.find(RECORD_ID)

    asyncio.run(find_twice())

    assert client.project_names == ["nagalge-eval"]


def test_런_목록을_한_번에_보낸다(store, client):
    asyncio.run(store.create([{"id": "1"}, {"id": "2"}]))

    assert client.sent == [[{"id": "1"}, {"id": "2"}]]


def test_키가_없으면_LANGSMITH_UNAVAILABLE():
    with pytest.raises(AiServerError) as error:
        LangSmithStore(Settings(_env_file=None))

    assert error.value.code is ErrorCode.LANGSMITH_UNAVAILABLE
