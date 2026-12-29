"""닫힌 건의 LangSmith 기록 삭제 (IAPI-011).

회사 ID와 건 ID가 **모두** 맞는 트레이스만 지운다. LangSmith 필터는 후보를 줄이는 데만 쓰고,
받은 런의 metadata(companyId, handoverId)를 다시 대조한 뒤 trace ID를 지정해 지운다.

- 대상은 LANGSMITH_PROJECT 하나다. 평가 기록(IAPI-010) 프로젝트는 보존 대상이라 건드리지 않는다.
- 트레이스를 남기는 쪽이 metadata에 companyId, handoverId를 넣어야 찾을 수 있다.
- LangSmith는 삭제를 접수한 뒤 나중에 지운다. 끝나기를 기다리지 않고 접수한 수를 돌려준다.
- 재시도는 부르는 쪽(JOB-09)이 한다. 중간에 실패해도 다시 부르면 남은 것부터 지워진다.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from langsmith import Client

from app.core.config import Settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.common import Scope
from app.schemas.trace_deletion import TraceDeletionRequest, TraceDeletionResponse
from app.shared.langsmith_errors import langsmith_guard, to_langsmith_error

logger = logging.getLogger(__name__)

MAX_DELETE_TRACES = 1000  # LangSmith 삭제 요청 하나에 넣을 수 있는 trace ID 수
PAGE_SIZE = 1000
# 기간을 주지 않으면 LangSmith가 최근 하루만 찾는다. 서비스 시작보다 앞선 시각이면 된다
SEARCH_FROM = datetime(2020, 1, 1, tzinfo=UTC)

# LangSmith SDK에 트레이스 삭제 메서드가 없어 공식 API를 직접 부른다
DELETE_RUNS_PATH = "/api/v1/runs/delete"


@dataclass(frozen=True)
class TracedRun:
    trace_id: str
    metadata: dict[str, Any]


class TraceStore(Protocol):
    """LangSmith를 직접 부르는 부분. 실패하면 AiServerError(LANGSMITH_*)를 던진다."""

    def find_candidates(self, scope: Scope) -> AsyncIterator[TracedRun]:
        """그 건의 것일 수 있는 런. 다른 건의 런이 섞여 있을 수 있다."""
        ...

    async def delete(self, trace_ids: list[str]) -> None: ...


class TraceDeleter(Protocol):
    async def delete(
        self, request: TraceDeletionRequest, call: InternalCall
    ) -> TraceDeletionResponse: ...


def is_in_scope(metadata: dict[str, Any], scope: Scope) -> bool:
    """회사와 건이 모두 같을 때만 참. 하나라도 없으면 지우지 않는다."""
    company_id = metadata.get("companyId")
    handover_id = metadata.get("handoverId")
    if company_id is None or handover_id is None:
        return False

    # 남기는 쪽이 숫자로 넣었을 수 있어 문자열로 맞춘다
    return str(company_id) == scope.company_id and str(handover_id) == scope.handover_id


class LangSmithTraceDeleter:
    def __init__(self, store: TraceStore, timeout_seconds: float) -> None:
        self._store = store
        self._timeout_seconds = timeout_seconds

    async def delete(
        self, request: TraceDeletionRequest, call: InternalCall
    ) -> TraceDeletionResponse:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                trace_ids = await self._find_trace_ids(request.scope)
                await self._delete_all(trace_ids)
        except TimeoutError as e:
            raise AiServerError(
                ErrorCode.LANGSMITH_TIMEOUT,
                detail=f"{self._timeout_seconds}초 안에 끝나지 않음",
            ) from e

        logger.info(
            "회사 %s 건 %s LangSmith 트레이스 %d개 삭제 접수 (trace %s)",
            request.scope.company_id,
            request.scope.handover_id,
            len(trace_ids),
            call.trace_id,
        )

        return TraceDeletionResponse(deleted_count=len(trace_ids))

    async def _find_trace_ids(self, scope: Scope) -> list[str]:
        """지우면서 다음 쪽을 읽으면 빠지는 것이 생길 수 있어, 지우기 전에 모두 찾는다."""
        # 한 트레이스에 런이 여러 개라 중복을 없앤다. set과 달리 찾은 순서를 지킨다
        trace_ids: dict[str, None] = {}
        async for run in self._store.find_candidates(scope):
            if is_in_scope(run.metadata, scope):
                trace_ids[run.trace_id] = None

        return list(trace_ids)

    async def _delete_all(self, trace_ids: list[str]) -> None:
        for start in range(0, len(trace_ids), MAX_DELETE_TRACES):
            await self._store.delete(trace_ids[start : start + MAX_DELETE_TRACES])


class FakeTraceDeleter:
    """FAKE_AI=true이고 LangSmith 키가 없을 때 쓴다. 남긴 기록이 없으므로 0이다."""

    async def delete(
        self, request: TraceDeletionRequest, call: InternalCall
    ) -> TraceDeletionResponse:
        return TraceDeletionResponse(deleted_count=0)


class LangSmithTraceStore:
    """langsmith SDK로 찾고 지운다."""

    def __init__(self, settings: Settings) -> None:
        if settings.langsmith_api_key is None:
            raise AiServerError(
                ErrorCode.LANGSMITH_UNAVAILABLE, detail="LANGSMITH_API_KEY 없음"
            )

        self._client = Client(
            api_url=settings.langsmith_endpoint,
            api_key=settings.langsmith_api_key.get_secret_value(),
            timeout_ms=int(settings.langsmith_timeout_seconds * 1000),
            auto_batch_tracing=False,
        )
        self._project = settings.langsmith_project
        self._project_id: str | None = None

    async def find_candidates(self, scope: Scope) -> AsyncIterator[TracedRun]:
        project_id = await self._find_project_id()
        if project_id is None:
            return

        runs = await langsmith_guard(asyncio.to_thread(lambda: self._client.runs))
        try:
            async for run in runs.query_v2(
                project_ids=[project_id],
                filter=_build_handover_filter(scope),
                min_start_time=SEARCH_FROM,
                selects=["TRACE_ID", "METADATA"],
                page_size=PAGE_SIZE,
            ):
                if run.trace_id:
                    yield TracedRun(run.trace_id, dict(run.metadata or {}))
        except Exception as e:  # SDK가 던지는 예외 종류가 정해져 있지 않다
            raise to_langsmith_error(e) from e

    async def delete(self, trace_ids: list[str]) -> None:
        body = json.dumps({"session_id": self._project_id, "trace_ids": trace_ids})
        await langsmith_guard(
            asyncio.to_thread(
                self._client.request_with_retries,
                "POST",
                DELETE_RUNS_PATH,
                request_kwargs={
                    "data": body,
                    "headers": {"Content-Type": "application/json"},
                },
            )
        )

    async def _find_project_id(self) -> str | None:
        """프로젝트가 없으면 None. 아직 남긴 기록이 없는 것이므로 새로 만들지 않는다."""
        if self._project_id is not None:
            return self._project_id

        # 처음 꺼낼 때 SDK가 서버 버전을 동기로 읽으므로 스레드에서 꺼낸다
        sessions = await langsmith_guard(
            asyncio.to_thread(lambda: self._client.sessions)
        )
        try:
            # 이름이 비슷한 프로젝트도 나올 수 있어 정확히 같은 것만 고른다
            async for project in sessions.list_v2(name=self._project):
                if project.name == self._project:
                    self._project_id = str(project.id)
                    break
        except Exception as e:  # SDK가 던지는 예외 종류가 정해져 있지 않다
            raise to_langsmith_error(e) from e

        return self._project_id


def _build_handover_filter(scope: Scope) -> str:
    # 건 ID는 숫자만 통과한 값(BIGINT_ID)이라 따옴표가 섞일 수 없다
    return (
        'and(eq(metadata_key, "handoverId"), '
        f'eq(metadata_value, "{scope.handover_id}"))'
    )
