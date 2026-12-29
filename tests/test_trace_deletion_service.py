"""IAPI-011 LangSmith 기록 삭제 서비스 테스트.

삭제 규칙은 가짜 저장소로, LangSmith 요청 모양은 진짜 SDK 를 로컬 가짜 서버에 붙여 확인한다.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import UUID

import pytest

from app.core.config import Settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.trace_deletion import TraceDeletionRequest
from app.services.trace_deletion_service import (
    LangSmithTraceDeleter,
    LangSmithTraceStore,
    TracedRun,
)

CALL = InternalCall(run_scope="scope", trace_id="trace-1")
REQ = TraceDeletionRequest.model_validate(
    {"scope": {"companyId": "1", "handoverId": "2"}}
)
MINE = {"companyId": "1", "handoverId": "2"}


class FakeStore:
    def __init__(self, runs=(), error: Exception | None = None, delay: float = 0):
        self.runs = list(runs)
        self.batches: list[list[str]] = []
        self.error = error
        self.delay = delay

    async def find_candidates(self, scope):
        await asyncio.sleep(self.delay)
        for run in self.runs:
            yield run

    async def delete(self, trace_ids):
        if self.error:
            raise self.error
        self.batches.append(trace_ids)
        self.runs = [r for r in self.runs if r.trace_id not in trace_ids]


def delete(store, timeout=5.0) -> int:
    deleter = LangSmithTraceDeleter(store, timeout)
    return asyncio.run(deleter.delete(REQ, CALL)).deleted_count


def test_deletes_only_when_company_and_handover_both_match():
    store = FakeStore(
        [
            TracedRun("mine", MINE),
            TracedRun("same-company", {"companyId": "1", "handoverId": "3"}),
            TracedRun("same-handover", {"companyId": "9", "handoverId": "2"}),
            TracedRun("no-company", {"handoverId": "2"}),
            TracedRun("no-metadata", {}),
        ]
    )
    assert delete(store) == 1
    assert store.batches == [["mine"]]


def test_numeric_metadata_matches():
    store = FakeStore([TracedRun("t", {"companyId": 1, "handoverId": 2})])
    assert delete(store) == 1


def test_counts_a_trace_once_even_with_many_runs():
    store = FakeStore(
        [TracedRun("t1", MINE), TracedRun("t1", MINE), TracedRun("t2", MINE)]
    )
    assert delete(store) == 2
    assert store.batches == [["t1", "t2"]]


def test_splits_into_batches_of_1000():
    store = FakeStore([TracedRun(f"t{i}", MINE) for i in range(2001)])
    assert delete(store) == 2001
    assert [len(b) for b in store.batches] == [1000, 1000, 1]


def test_repeating_finds_nothing_left():
    store = FakeStore([TracedRun("t", MINE)])
    assert delete(store) == 1
    assert delete(store) == 0
    assert len(store.batches) == 1  # 지울 것이 없으면 삭제를 부르지 않는다


def test_timeout():
    with pytest.raises(AiServerError) as e:
        delete(FakeStore(delay=5), timeout=0.05)
    assert e.value.code is ErrorCode.LANGSMITH_TIMEOUT


def test_delete_failure_is_raised():
    error = AiServerError(ErrorCode.LANGSMITH_UNAVAILABLE)
    with pytest.raises(AiServerError) as e:
        delete(FakeStore([TracedRun("t", MINE)], error=error))
    assert e.value.code is ErrorCode.LANGSMITH_UNAVAILABLE


# ── 진짜 SDK + 로컬 가짜 LangSmith ────────────────────────────────────

PROJECT_ID = "11111111-1111-4111-8111-111111111111"
T1, T2, OTHER = (str(UUID(int=i, version=4)) for i in (1, 2, 3))


class FakeLangSmith:
    def __init__(self):
        self.projects = [{"id": PROJECT_ID, "name": "nagalge-ai"}]
        self.pages = {
            None: ([(T1, MINE), (OTHER, {"companyId": "9", "handoverId": "2"})], "p2"),
            "p2": ([(T2, MINE)], None),
        }
        self.delete_status = 200
        self.queries: list[dict] = []
        self.deletes: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.endswith("/info"):
                    self.reply(200, {"version": "0.18.0"})
                elif self.path.startswith("/api/v2/sessions"):
                    self.reply(200, {"items": outer.projects, "next_cursor": None})
                else:
                    self.reply(404, {"detail": self.path})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/v2/runs/query":
                    outer.queries.append(body)
                    runs, cursor = outer.pages[body.get("cursor")]
                    items = [{"id": t, "trace_id": t, "metadata": m} for t, m in runs]
                    self.reply(200, {"items": items, "next_cursor": cursor})
                elif self.path == "/api/v1/runs/delete":
                    outer.deletes.append(body)
                    self.reply(outer.delete_status, {})
                else:
                    self.reply(404, {"detail": self.path})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def store(self) -> LangSmithTraceStore:
        return LangSmithTraceStore(
            Settings(_env_file=None, langsmith_api_key="k", langsmith_endpoint=self.url)
        )


@pytest.fixture
def langsmith():
    fake = FakeLangSmith()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def test_sdk_reads_all_pages_and_deletes_by_trace_id(langsmith):
    assert delete(langsmith.store(), timeout=20) == 2
    assert langsmith.deletes == [{"session_id": PROJECT_ID, "trace_ids": [T1, T2]}]

    first = langsmith.queries[0]
    assert len(langsmith.queries) == 2
    assert first["project_ids"] == [PROJECT_ID]
    assert first["min_start_time"].startswith(
        "2020-01-01"
    )  # 기본값(최근 하루)이 아니다
    assert first["filter"] == (
        'and(eq(metadata_key, "handoverId"), eq(metadata_value, "2"))'
    )


def test_sdk_missing_project_means_nothing_to_delete(langsmith):
    langsmith.projects = [{"id": PROJECT_ID, "name": "nagalge-ai-old"}]
    assert delete(langsmith.store(), timeout=20) == 0
    assert langsmith.queries == []
    assert langsmith.deletes == []


def test_sdk_rejected_delete_is_unavailable(langsmith):
    langsmith.delete_status = 403  # 키에 삭제 권한이 없을 때
    with pytest.raises(AiServerError) as e:
        delete(langsmith.store(), timeout=20)
    assert e.value.code is ErrorCode.LANGSMITH_UNAVAILABLE
