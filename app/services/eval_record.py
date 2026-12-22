"""IAPI-010 LangSmith 평가 기록. 평가 실행 하나를 LangSmith 에 트레이스 하나로 남긴다.

- 루트 런: 실행 전체 (ID = recordId). 출력에 검색 방식별 집계를 둔다.
- 자식 런: 결과 행 하나씩 (ID = uuid5(recordId, resultId)). 질문·기대 답·답·판정·점수·근거 위치.

멱등성: recordId 는 Spring 이 실행 행에 처음 저장한 UUID 이고 다시 기록할 때(JOB-11·API-056)도 같다.
기록하기 전에 같은 ID 의 루트 런이 이미 있는지 먼저 보고, 있으면 새로 만들지 않고 그 주소만 돌려준다.
(첫 기록의 응답이 유실된 경우.) 이미 있는 기록이 다른 회사·건·실행의 것이면 IDEMPOTENCY_CONFLICT.
런 ID 가 정해져 있으므로 같은 요청이 겹쳐 두 번 보내져도 LangSmith 에는 같은 런으로 들어간다.

SDK 의 일괄 전송은 실패해도 예외 없이 로그만 남기므로, 만든 뒤 루트 런이 조회될 때까지 확인하고서야
주소를 돌려준다. 시간 안에 보이지 않으면 LANGSMITH_TIMEOUT.

답 생성·채점을 다시 하지 않고, 받은 값을 고치지 않고 그대로 남긴다.
"""

import asyncio
import logging
from collections.abc import Awaitable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from uuid import UUID, uuid5

from app.core.config import Settings, get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.eval_record import RecordItem, RecordRequest, RecordResponse

logger = logging.getLogger(__name__)

RUN_KIND = "nagalge_eval_run"  # 루트 런 metadata.kind


@dataclass(frozen=True)
class ExistingRecord:
    """LangSmith 에 이미 있는 루트 런."""

    metadata: dict[str, Any]
    url: str


class RecordStore(Protocol):
    """LangSmith 와 직접 말하는 부분. 실패하면 AiServerError(LANGSMITH_*) 를 던진다."""

    async def find(self, record_id: UUID) -> ExistingRecord | None: ...

    async def create(self, runs: list[dict[str, Any]]) -> None:
        """루트·자식 런을 보낸다. 들어갔는지는 find 로 확인한다."""
        ...


def root_metadata(req: RecordRequest) -> dict[str, Any]:
    return {
        "kind": RUN_KIND,
        "companyId": req.scope.company_id,
        "handoverId": req.scope.handover_id,
        "runId": req.run_id,
        "recordId": str(req.record_id),
        "purpose": req.purpose.value,
        "searchMode": req.search_mode.value,
    }


def same_run(existing: dict[str, Any], req: RecordRequest) -> bool:
    mine = root_metadata(req)
    return all(existing.get(k) == mine[k] for k in ("companyId", "handoverId", "runId"))


def item_run_id(record_id: UUID, item: RecordItem) -> UUID:
    """자식 런 ID. 같은 실행·결과 행이면 몇 번 보내도 같다."""
    return uuid5(record_id, f"eval-result:{item.result_id}")


def _dotted(at: datetime, run_id: UUID) -> str:
    """LangSmith dotted_order 한 칸: 시작 시각(UTC, 마이크로초) + 런 ID."""
    return at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ") + str(run_id)


def build_runs(req: RecordRequest, project: str, now: datetime) -> list[dict[str, Any]]:
    """요청 하나 → LangSmith 런 목록 (루트 먼저). 값은 받은 그대로 넣는다."""
    started = req.started_at
    root_id = req.record_id
    root_dotted = _dotted(started, root_id)
    end = max(now, started)
    runs: list[dict[str, Any]] = [
        {
            "id": str(root_id),
            "trace_id": str(root_id),
            "dotted_order": root_dotted,
            "name": f"eval-run:{req.run_id}",
            "run_type": "chain",
            "session_name": project,
            "start_time": started,
            "end_time": end,
            "inputs": {
                "purpose": req.purpose.value,
                "searchMode": req.search_mode.value,
                "itemCount": len(req.items),
            },
            "outputs": {
                "modes": [m.model_dump(mode="json", by_alias=True) for m in req.modes]
            },
            "extra": {"metadata": root_metadata(req)},
            "tags": ["eval", req.purpose.value, req.search_mode.value],
        }
    ]
    for i, item in enumerate(req.items):
        # 자식 순서를 요청 순서대로 두려고 시작 시각을 1마이크로초씩 민다
        at = started + timedelta(microseconds=i + 1)
        run_id = item_run_id(root_id, item)
        runs.append(
            {
                "id": str(run_id),
                "trace_id": str(root_id),
                "parent_run_id": str(root_id),
                "dotted_order": f"{root_dotted}.{_dotted(at, run_id)}",
                "name": f"{item.search_mode.value}:{item.result_id}",
                "run_type": "chain",
                "session_name": project,
                "start_time": at,
                "end_time": end,
                "inputs": {
                    "question": item.question,
                    "expectedAnswer": item.expected_answer,
                    "evidenceSpans": [s.model_dump() for s in item.evidence_spans],
                },
                "outputs": {
                    "answer": item.answer,
                    "result": item.result.value,
                    "score": item.score,
                    "factJudgements": [
                        j.model_dump(mode="json", by_alias=True)
                        for j in item.fact_judgements
                    ],
                    "evidence": [s.model_dump() for s in item.evidence],
                },
                "extra": {
                    "metadata": {
                        "runId": req.run_id,
                        "resultId": item.result_id,
                        "searchMode": item.search_mode.value,
                        "result": item.result.value,
                    }
                },
                "tags": ["eval", item.search_mode.value],
            }
        )
    return runs


class Recorder(Protocol):
    async def record(
        self, req: RecordRequest, call: InternalCall
    ) -> RecordResponse: ...


class LangSmithRecorder:
    """LangSmith 에 기록한다. 전체 시간 제한을 넘기면 LANGSMITH_TIMEOUT.
    재시도는 하지 않는다. 실패하면 Spring 이 record_failed 로 두고 API-056 으로 다시 부른다."""

    def __init__(
        self,
        store: RecordStore,
        project: str,
        timeout_seconds: float,
        poll_seconds: float = 1.0,
    ):
        self._store = store
        self._project = project
        self._timeout = timeout_seconds
        self._poll = poll_seconds

    async def record(self, req: RecordRequest, call: InternalCall) -> RecordResponse:
        try:
            return await asyncio.wait_for(self._record(req, call), self._timeout)
        except TimeoutError as e:
            raise AiServerError(
                ErrorCode.LANGSMITH_TIMEOUT, f"{self._timeout}초 안에 끝나지 않음"
            ) from e

    async def _record(self, req: RecordRequest, call: InternalCall) -> RecordResponse:
        existing = await self._store.find(req.record_id)
        if existing is None:
            runs = build_runs(req, self._project, datetime.now(UTC))
            await self._store.create(runs)
            existing = await self._wait_visible(req.record_id)
            logger.info(
                "평가 실행 %s LangSmith 기록 (런 %d개, trace %s)",
                req.run_id,
                len(runs),
                call.trace_id,
            )
        else:
            logger.info("평가 실행 %s 는 이미 LangSmith 에 기록됨", req.run_id)
        if not same_run(existing.metadata, req):
            raise AiServerError(
                ErrorCode.IDEMPOTENCY_CONFLICT,
                f"recordId {req.record_id} 는 다른 실행의 기록",
            )
        return RecordResponse(url=existing.url)

    async def _wait_visible(self, record_id: UUID) -> ExistingRecord:
        """보낸 루트 런이 조회될 때까지 기다린다. 전체 시간 제한은 record() 가 건다."""
        while True:
            await asyncio.sleep(self._poll)
            found = await self._store.find(record_id)
            if found is not None:
                return found


class FakeRecorder:
    """FAKE_AI=true 이고 LangSmith 키가 없을 때. 기록하지 않고 같은 recordId 면 같은 주소를 준다."""

    async def record(self, req: RecordRequest, call: InternalCall) -> RecordResponse:
        return RecordResponse(url=f"http://localhost/fake-langsmith/{req.record_id}")


# ── LangSmith SDK 연결 ────────────────────────────────────────────────


def _to_langsmith_error(e: Exception) -> AiServerError:
    """LangSmith SDK 예외 → 명세 오류 코드. 상세 내용은 로그(detail)에만 남긴다."""
    import httpx
    import requests
    from langsmith import _exceptions as api_errors
    from langsmith import utils as ls_utils

    detail = f"{type(e).__name__}: {e}"
    timeouts = (
        api_errors.APITimeoutError,
        ls_utils.LangSmithRequestTimeout,
        httpx.TimeoutException,
        requests.Timeout,
    )
    if isinstance(e, timeouts):
        return AiServerError(ErrorCode.LANGSMITH_TIMEOUT, detail)
    return AiServerError(ErrorCode.LANGSMITH_UNAVAILABLE, detail)


async def _guard[T](work: Awaitable[T]) -> T:
    try:
        return await work
    except AiServerError:
        raise
    except Exception as e:  # SDK 가 던지는 모든 예외를 명세 코드로 바꾼다
        raise _to_langsmith_error(e) from e


class LangSmithStore:
    """langsmith SDK 로 런을 찾고 만든다. 프로젝트는 처음 쓸 때 한 번 찾거나 만든다."""

    def __init__(self, settings: Settings):
        if settings.langsmith_api_key is None:
            raise AiServerError(
                ErrorCode.LANGSMITH_UNAVAILABLE, "LANGSMITH_API_KEY 없음"
            )
        from langsmith import Client

        timeout_ms = int(settings.langsmith_timeout_seconds * 1000)
        self._client = Client(
            api_url=settings.langsmith_endpoint,
            api_key=settings.langsmith_api_key.get_secret_value(),
            timeout_ms=timeout_ms,
            auto_batch_tracing=False,  # 기록이 끝났는지 응답 전에 알아야 한다
        )
        self._project = settings.langsmith_eval_project
        self._project_id: str | None = None
        self._resources: tuple[Any, Any] | None = None

    async def _api(self) -> tuple[Any, Any]:
        """(runs, sessions) 리소스. 처음 꺼낼 때 SDK 가 서버 버전(GET /info)을 동기로 읽으므로
        이벤트 루프를 막지 않게 스레드에서 한 번만 꺼낸다."""
        if self._resources is None:
            self._resources = await _guard(
                asyncio.to_thread(lambda: (self._client.runs, self._client.sessions))
            )
        return self._resources

    async def _pid(self) -> str:
        if self._project_id is None:
            _, sessions = await self._api()
            project = await _guard(
                sessions.create_v2(type="PROJECT", name=self._project, upsert=True)
            )
            self._project_id = str(project.id)
        return self._project_id

    async def find(self, record_id: UUID) -> ExistingRecord | None:
        from langsmith import _exceptions as api_errors

        pid = await self._pid()
        runs, _ = await self._api()
        try:
            run = await runs.retrieve(
                str(record_id), project_id=pid, selects=["ID", "METADATA"]
            )
        except api_errors.NotFoundError:
            return None
        except Exception as e:
            raise _to_langsmith_error(e) from e
        metadata = getattr(run, "metadata", None) or {}
        return ExistingRecord(metadata=dict(metadata), url=await self.url(record_id))

    async def create(self, runs: list[dict[str, Any]]) -> None:
        # 보내기 실패는 SDK 가 로그만 남긴다. 들어갔는지는 부르는 쪽이 find 로 확인한다
        await _guard(asyncio.to_thread(self._client.batch_ingest_runs, create=runs))

    async def url(self, record_id: UUID) -> str:
        pid = await self._pid()
        runs, _ = await self._api()
        res = await _guard(
            runs.get_url(str(record_id), project_id=pid, trace_id=str(record_id))
        )
        if not res.url:
            raise AiServerError(
                ErrorCode.LANGSMITH_UNAVAILABLE, "기록 주소가 비어 있음"
            )
        return res.url


_store: LangSmithStore | None = None


def get_recorder() -> Recorder:
    settings = get_settings()
    if settings.langsmith_api_key is None and settings.fake_ai:
        return FakeRecorder()
    global _store
    if _store is None:  # 클라이언트·프로젝트 ID 를 재사용한다
        _store = LangSmithStore(settings)
    return LangSmithRecorder(
        _store,
        settings.langsmith_eval_project,
        settings.langsmith_timeout_seconds,
        settings.langsmith_poll_seconds,
    )
