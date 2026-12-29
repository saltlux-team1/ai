"""IAPI-010 평가 기록 서비스 단위 테스트 (가짜 LangSmith 저장소로)."""

import asyncio
from datetime import UTC, datetime
from uuid import UUID

import pytest

from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.eval_record import EvalRecordRequest
from app.services.eval_record_service import (
    ExistingRecord,
    LangSmithRecorder,
    build_runs,
    create_item_run_id,
)
from app.shared.langsmith_errors import to_langsmith_error

RECORD_ID = UUID("0f8b2c1e-4a8e-4c1f-9d55-2b6f8e1a7c30")
CALL = InternalCall(run_scope="scope", trace_id="trace-1")

BODY = {
    "scope": {"companyId": "1", "handoverId": "2"},
    "runId": "61",
    "recordId": str(RECORD_ID),
    "purpose": "test",
    "searchMode": "compare",
    "startedAt": "2026-12-14T10:00:00+09:00",
    "modes": [
        {
            "searchMode": "graph",
            "accuracy": 0.8,
            "recallAt5": 1.0,
            "precisionAt5": 0.2,
            "mrr": 1.0,
            "gradedCount": 1,
            "errorCount": 0,
            "costUsd": 0.0012,
        },
        {
            "searchMode": "vector",
            "accuracy": None,
            "recallAt5": None,
            "precisionAt5": None,
            "mrr": None,
            "gradedCount": 0,
            "errorCount": 1,
            "costUsd": 0,
        },
    ],
    "items": [
        {
            "resultId": "9001",
            "searchMode": "graph",
            "question": "월말 정산은 누가 하나요?",
            "expectedAnswer": "재무팀 김 대리가 매달 25일에 합니다.",
            "answer": "재무팀 김 대리가 합니다.",
            "result": "graded",
            "score": 4,
            "factJudgements": [
                {"kind": "required", "fact": "재무팀 김 대리", "verdict": "correct"}
            ],
            "evidenceSpans": [{"doc_id": "d1", "start_char": 0, "end_char": 10}],
            "evidence": [{"doc_id": "d1", "start_char": 2, "end_char": 8}],
        },
        {
            "resultId": "9002",
            "searchMode": "vector",
            "question": "월말 정산은 누가 하나요?",
            "expectedAnswer": "재무팀 김 대리가 매달 25일에 합니다.",
            "answer": None,
            "result": "error",
            "score": None,
            "factJudgements": [],
            "evidenceSpans": [{"doc_id": "d1", "start_char": 0, "end_char": 10}],
            "evidence": [],
        },
    ],
}


def request(**changes) -> EvalRecordRequest:
    return EvalRecordRequest.model_validate(BODY | changes)


class FakeStore:
    """LangSmith 대신. created 에 받은 런을 쌓고, visible_after 번 조회한 뒤부터 보이게 한다."""

    def __init__(self, existing: dict | None = None, visible_after: int = 0):
        self.records: dict[UUID, dict] = {}
        if existing is not None:
            self.records[RECORD_ID] = existing
        self.created: list[list[dict]] = []
        self.finds = 0
        self.visible_after = visible_after
        self.fail: AiServerError | None = None

    async def find(self, record_id):
        self.finds += 1
        if self.fail:
            raise self.fail
        meta = self.records.get(record_id)
        if meta is None or self.finds <= self.visible_after:
            return None
        return ExistingRecord(metadata=meta, url=f"https://smith/r/{record_id}")

    async def create(self, runs):
        self.created.append(runs)
        root = runs[0]
        self.records[UUID(root["id"])] = root["extra"]["metadata"]

    async def url(self, record_id):
        return f"https://smith/r/{record_id}"


def recorder(store, timeout=5.0) -> LangSmithRecorder:
    return LangSmithRecorder(store, "nagalge-eval", timeout, poll_seconds=0)


def test_creates_root_and_children_then_returns_url():
    store = FakeStore()
    res = asyncio.run(recorder(store).record(request(), CALL))

    assert res.url == f"https://smith/r/{RECORD_ID}"
    assert len(store.created) == 1
    root, *children = store.created[0]
    assert root["id"] == str(RECORD_ID)
    assert root["extra"]["metadata"]["runId"] == "61"
    assert [c["parent_run_id"] for c in children] == [str(RECORD_ID)] * 2
    assert all(c["trace_id"] == str(RECORD_ID) for c in children)


def test_existing_record_is_not_created_again():
    """첫 기록 응답이 유실돼 JOB-11 이 같은 recordId 로 다시 부른 경우."""
    store = FakeStore()
    asyncio.run(recorder(store).record(request(), CALL))
    res = asyncio.run(recorder(store).record(request(), CALL))

    assert res.url == f"https://smith/r/{RECORD_ID}"
    assert len(store.created) == 1


def test_waits_until_record_is_visible():
    store = FakeStore(visible_after=3)
    res = asyncio.run(recorder(store).record(request(), CALL))
    assert res.url.endswith(str(RECORD_ID))
    assert store.finds == 4


def test_record_of_other_run_is_conflict():
    store = FakeStore(existing={"companyId": "1", "handoverId": "2", "runId": "60"})
    with pytest.raises(AiServerError) as e:
        asyncio.run(recorder(store).record(request(), CALL))
    assert e.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
    assert store.created == []


def test_never_visible_is_timeout():
    store = FakeStore(visible_after=10**9)
    with pytest.raises(AiServerError) as e:
        asyncio.run(recorder(store, timeout=0.05).record(request(), CALL))
    assert e.value.code is ErrorCode.LANGSMITH_TIMEOUT


def test_store_error_is_passed_through():
    store = FakeStore()
    store.fail = AiServerError(ErrorCode.LANGSMITH_UNAVAILABLE, "down")
    with pytest.raises(AiServerError) as e:
        asyncio.run(recorder(store).record(request(), CALL))
    assert e.value.code is ErrorCode.LANGSMITH_UNAVAILABLE


def test_build_runs_keeps_values_and_stable_ids():
    req = request()
    now = datetime(2026, 12, 14, 2, 0, tzinfo=UTC)
    runs = build_runs(req, "nagalge-eval", now)
    again = build_runs(req, "nagalge-eval", now)

    assert [r["id"] for r in runs] == [r["id"] for r in again]
    root, graph, vector = runs
    assert root["dotted_order"] == "20261214T010000000000Z" + str(RECORD_ID)
    assert graph["id"] == str(create_item_run_id(RECORD_ID, req.items[0]))
    assert graph["dotted_order"].startswith(root["dotted_order"] + ".")
    assert graph["start_time"] < vector["start_time"]  # 요청 순서 유지
    assert root["session_name"] == "nagalge-eval"
    assert root["outputs"]["modes"][1]["accuracy"] is None
    assert root["outputs"]["modes"][0]["recallAt5"] == 1.0
    assert graph["outputs"]["score"] == 4
    assert graph["outputs"]["factJudgements"] == [
        {"kind": "required", "fact": "재무팀 김 대리", "verdict": "correct"}
    ]
    assert graph["outputs"]["evidence"] == [
        {"doc_id": "d1", "start_char": 2, "end_char": 8}
    ]
    assert vector["outputs"]["answer"] is None
    assert vector["outputs"]["result"] == "error"


def test_sdk_errors_map_to_spec_codes():
    import httpx
    from langsmith import utils as ls_utils

    assert (
        to_langsmith_error(httpx.ReadTimeout("slow")).code
        is ErrorCode.LANGSMITH_TIMEOUT
    )
    assert (
        to_langsmith_error(ls_utils.LangSmithConnectionError("down")).code
        is ErrorCode.LANGSMITH_UNAVAILABLE
    )
    assert (
        to_langsmith_error(ls_utils.LangSmithAuthError("key")).code
        is ErrorCode.LANGSMITH_UNAVAILABLE
    )
