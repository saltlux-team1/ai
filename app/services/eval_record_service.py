"""LangSmith 평가 기록 (IAPI-010). 평가 실행 하나를 LangSmith에 트레이스 하나로 남긴다.

- 루트 런: 실행 전체 (ID = recordId). 출력에 검색 방식별 집계를 둔다.
- 자식 런: 결과 행 하나씩 (ID = uuid5(recordId, resultId)). 질문, 기대 답, 답, 판정, 점수, 근거 위치.

recordId는 다시 기록할 때(JOB-11, API-056)도 같다. 그래서 같은 ID의 루트 런이 이미 있으면
새로 만들지 않고 주소만 돌려준다. 첫 기록의 응답이 유실된 경우다.
런 ID가 정해져 있으므로 같은 요청이 겹쳐 두 번 가도 LangSmith에는 같은 런으로 들어간다.

SDK의 일괄 전송은 실패해도 예외 없이 로그만 남긴다. 그래서 루트 런이 조회될 때까지 확인한 뒤
주소를 돌려준다. 답 생성과 채점은 다시 하지 않고 받은 값을 그대로 남긴다.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from uuid import UUID, uuid5

from langsmith import Client
from langsmith import _exceptions as api_errors

from app.core.config import Settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.eval_record import EvalRecordRequest, EvalRecordResponse, RecordItem
from app.shared.langsmith_errors import langsmith_guard, to_langsmith_error

logger = logging.getLogger(__name__)

ROOT_RUN_KIND = "nagalge_eval_run"
RUN_TYPE = "chain"
RUN_TAG = "eval"

# 이 값이 모두 같아야 같은 평가 실행의 기록이다
IDENTITY_KEYS = ("companyId", "handoverId", "runId")


# ====================================
# LangSmith 런 만들기
# ====================================


def build_runs(
    request: EvalRecordRequest, project: str, now: datetime
) -> list[dict[str, Any]]:
    """요청 하나를 LangSmith 런 목록으로 바꾼다. 루트 런이 맨 앞이다."""
    ended_at = max(now, request.started_at)
    root_run = _build_root_run(request, project, ended_at)
    item_runs = [
        _build_item_run(
            request, item, position=position, project=project, ended_at=ended_at
        )
        for position, item in enumerate(request.items, start=1)
    ]

    return [root_run, *item_runs]


def _build_root_run(
    request: EvalRecordRequest, project: str, ended_at: datetime
) -> dict[str, Any]:
    root_id = str(request.record_id)

    return {
        "id": root_id,
        "trace_id": root_id,
        "dotted_order": _to_dotted_order(request.started_at, request.record_id),
        "name": f"eval-run:{request.run_id}",
        "run_type": RUN_TYPE,
        "session_name": project,
        "start_time": request.started_at,
        "end_time": ended_at,
        "inputs": {
            "purpose": request.purpose.value,
            "searchMode": request.search_mode.value,
            "itemCount": len(request.items),
        },
        "outputs": {
            "modes": [
                mode.model_dump(mode="json", by_alias=True) for mode in request.modes
            ]
        },
        "extra": {"metadata": to_root_metadata(request)},
        "tags": [RUN_TAG, request.purpose.value, request.search_mode.value],
    }


def _build_item_run(
    request: EvalRecordRequest,
    item: RecordItem,
    *,
    position: int,
    project: str,
    ended_at: datetime,
) -> dict[str, Any]:
    root_id = request.record_id
    run_id = create_item_run_id(root_id, item)
    # LangSmith가 요청 순서대로 보여 주게 시작 시각을 1마이크로초씩 민다
    started_at = request.started_at + timedelta(microseconds=position)
    root_order = _to_dotted_order(request.started_at, root_id)

    return {
        "id": str(run_id),
        "trace_id": str(root_id),
        "parent_run_id": str(root_id),
        "dotted_order": f"{root_order}.{_to_dotted_order(started_at, run_id)}",
        "name": f"{item.search_mode.value}:{item.result_id}",
        "run_type": RUN_TYPE,
        "session_name": project,
        "start_time": started_at,
        "end_time": ended_at,
        "inputs": {
            "question": item.question,
            "expectedAnswer": item.expected_answer,
            "evidenceSpans": [span.model_dump() for span in item.evidence_spans],
        },
        "outputs": _to_item_outputs(item),
        "extra": {
            "metadata": {
                "runId": request.run_id,
                "resultId": item.result_id,
                "searchMode": item.search_mode.value,
                "result": item.result.value,
            }
        },
        "tags": [RUN_TAG, item.search_mode.value],
    }


def _to_item_outputs(item: RecordItem) -> dict[str, Any]:
    return {
        "answer": item.answer,
        "result": item.result.value,
        "score": item.score,
        "factJudgements": [
            judgement.model_dump(mode="json", by_alias=True)
            for judgement in item.fact_judgements
        ],
        "evidence": [span.model_dump() for span in item.evidence],
    }


def to_root_metadata(request: EvalRecordRequest) -> dict[str, Any]:
    return {
        "kind": ROOT_RUN_KIND,
        "companyId": request.scope.company_id,
        "handoverId": request.scope.handover_id,
        "runId": request.run_id,
        "recordId": str(request.record_id),
        "purpose": request.purpose.value,
        "searchMode": request.search_mode.value,
    }


def is_same_run(metadata: dict[str, Any], request: EvalRecordRequest) -> bool:
    expected = to_root_metadata(request)

    return all(metadata.get(key) == expected[key] for key in IDENTITY_KEYS)


def create_item_run_id(record_id: UUID, item: RecordItem) -> UUID:
    """같은 실행과 결과 행이면 몇 번 보내도 같은 ID다."""
    return uuid5(record_id, f"eval-result:{item.result_id}")


def _to_dotted_order(started_at: datetime, run_id: UUID) -> str:
    """LangSmith dotted_order의 한 마디: 시작 시각(UTC, 마이크로초) + 런 ID."""
    return started_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ") + str(run_id)


# ====================================
# 기록 흐름
# ====================================


@dataclass(frozen=True)
class ExistingRecord:
    """LangSmith에 이미 있는 루트 런."""

    metadata: dict[str, Any]
    url: str


class RecordStore(Protocol):
    """LangSmith를 직접 부르는 부분. 실패하면 AiServerError(LANGSMITH_*)를 던진다."""

    async def find(self, record_id: UUID) -> ExistingRecord | None: ...

    async def create(self, runs: list[dict[str, Any]]) -> None:
        """루트와 자식 런을 보낸다. 들어갔는지는 find로 확인한다."""
        ...


class Recorder(Protocol):
    async def record(
        self, request: EvalRecordRequest, call: InternalCall
    ) -> EvalRecordResponse: ...


class LangSmithRecorder:
    """LangSmith에 기록한다. 재시도는 하지 않는다.

    실패하면 Spring이 record_failed로 두고 API-056으로 다시 부른다.
    """

    def __init__(
        self,
        store: RecordStore,
        project: str,
        timeout_seconds: float,
        poll_seconds: float = 1.0,
    ) -> None:
        self._store = store
        self._project = project
        self._timeout_seconds = timeout_seconds
        self._poll_seconds = poll_seconds

    async def record(
        self, request: EvalRecordRequest, call: InternalCall
    ) -> EvalRecordResponse:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                record = await self._find_or_create(request, call)
        except TimeoutError as e:
            raise AiServerError(
                ErrorCode.LANGSMITH_TIMEOUT,
                detail=f"{self._timeout_seconds}초 안에 끝나지 않음",
            ) from e

        if not is_same_run(record.metadata, request):
            raise AiServerError(
                ErrorCode.IDEMPOTENCY_CONFLICT,
                detail=f"recordId {request.record_id}는 다른 실행의 기록",
            )

        return EvalRecordResponse(url=record.url)

    async def _find_or_create(
        self, request: EvalRecordRequest, call: InternalCall
    ) -> ExistingRecord:
        existing = await self._store.find(request.record_id)
        if existing is not None:
            logger.info("평가 실행 %s는 이미 LangSmith에 기록됨", request.run_id)
            return existing

        runs = build_runs(request, self._project, datetime.now(UTC))
        await self._store.create(runs)
        created = await self._wait_until_visible(request.record_id)
        logger.info(
            "평가 실행 %s LangSmith 기록 (런 %d개, trace %s)",
            request.run_id,
            len(runs),
            call.trace_id,
        )

        return created

    async def _wait_until_visible(self, record_id: UUID) -> ExistingRecord:
        """보낸 루트 런이 조회될 때까지 기다린다. 끝없이 돌지 않게 record()가 시간을 제한한다."""
        while True:
            await asyncio.sleep(self._poll_seconds)
            record = await self._store.find(record_id)
            if record is not None:
                return record


class FakeRecorder:
    """FAKE_AI=true이고 LangSmith 키가 없을 때 쓴다. 같은 recordId면 같은 주소를 준다."""

    async def record(
        self, request: EvalRecordRequest, call: InternalCall
    ) -> EvalRecordResponse:
        return EvalRecordResponse(
            url=f"http://localhost/fake-langsmith/{request.record_id}"
        )


# ====================================
# LangSmith SDK 연결
# ====================================


class LangSmithStore:
    """langsmith SDK로 런을 찾고 만든다."""

    def __init__(self, settings: Settings) -> None:
        if settings.langsmith_api_key is None:
            raise AiServerError(
                ErrorCode.LANGSMITH_UNAVAILABLE, detail="LANGSMITH_API_KEY 없음"
            )

        self._client = Client(
            api_url=settings.langsmith_endpoint,
            api_key=settings.langsmith_api_key.get_secret_value(),
            timeout_ms=int(settings.langsmith_timeout_seconds * 1000),
            auto_batch_tracing=False,  # 기록이 끝났는지 응답 전에 알아야 한다
        )
        self._project = settings.langsmith_eval_project
        self._project_id: str | None = None
        self._resources: tuple[Any, Any] | None = None

    async def find(self, record_id: UUID) -> ExistingRecord | None:
        project_id = await self._get_project_id()
        runs, _ = await self._get_resources()

        try:
            run = await runs.retrieve(
                str(record_id), project_id=project_id, selects=["ID", "METADATA"]
            )
        except api_errors.NotFoundError:
            return None
        except Exception as e:  # SDK가 던지는 예외 종류가 정해져 있지 않다
            raise to_langsmith_error(e) from e

        metadata = getattr(run, "metadata", None) or {}

        return ExistingRecord(
            metadata=dict(metadata), url=await self._get_url(record_id)
        )

    async def create(self, runs: list[dict[str, Any]]) -> None:
        await langsmith_guard(
            asyncio.to_thread(self._client.batch_ingest_runs, create=runs)
        )

    async def _get_url(self, record_id: UUID) -> str:
        project_id = await self._get_project_id()
        runs, _ = await self._get_resources()
        response = await langsmith_guard(
            runs.get_url(str(record_id), project_id=project_id, trace_id=str(record_id))
        )
        if not response.url:
            raise AiServerError(
                ErrorCode.LANGSMITH_UNAVAILABLE, detail="기록 주소가 비어 있음"
            )

        return response.url

    async def _get_project_id(self) -> str:
        """프로젝트가 없으면 만든다. 처음 한 번만 부른다."""
        if self._project_id is None:
            _, sessions = await self._get_resources()
            project = await langsmith_guard(
                sessions.create_v2(type="PROJECT", name=self._project, upsert=True)
            )
            self._project_id = str(project.id)

        return self._project_id

    async def _get_resources(self) -> tuple[Any, Any]:
        """(runs, sessions) 리소스.

        처음 꺼낼 때 SDK가 서버 버전을 동기로 읽어 이벤트 루프를 막으므로 스레드에서 꺼낸다.
        """
        if self._resources is None:
            self._resources = await langsmith_guard(
                asyncio.to_thread(lambda: (self._client.runs, self._client.sessions))
            )

        return self._resources
