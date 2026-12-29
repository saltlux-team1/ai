"""IAPI-011 닫힌 건의 LangSmith 기록 삭제.

회사 ID 와 건 ID 가 **모두** 맞는 트레이스만 지운다. LangSmith 필터는 후보를 줄이는 데만 쓰고,
받은 런의 metadata(companyId·handoverId)를 여기서 다시 대조한 뒤 trace ID 를 지정해 지운다.

- 대상은 LANGSMITH_PROJECT 하나다. 평가 기록(IAPI-010) 프로젝트는 보존 대상이라 건드리지 않는다.
- 트레이스를 남기는 쪽이 metadata 에 companyId·handoverId 를 넣어야 찾을 수 있다.
- LangSmith 는 삭제를 접수한 뒤 나중에 지운다. 끝나기를 기다리지 않고 접수한 수를 돌려준다.
- 재시도는 부르는 쪽(JOB-09)이 한다. 중간에 실패해도 다시 부르면 남은 것부터 지워진다.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from app.core.config import Settings, get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.common import Scope
from app.schemas.trace_deletion import TraceDeletionRequest, TraceDeletionResponse
from app.shared.langsmith_errors import langsmith_guard, to_langsmith_error

logger = logging.getLogger(__name__)

DELETE_BATCH = 1000  # LangSmith 삭제 요청 하나의 trace ID 한도
PAGE_SIZE = 1000
# 기간을 주지 않으면 LangSmith 가 최근 하루만 찾는다. 서비스 시작보다 앞선 시각이면 된다
SEARCH_FROM = datetime(2020, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class TracedRun:
    trace_id: str
    metadata: dict[str, Any]


class TraceStore(Protocol):
    """LangSmith 와 직접 말하는 부분. 실패하면 AiServerError(LANGSMITH_*) 를 던진다."""

    def candidates(self, scope: Scope) -> AsyncIterator[TracedRun]:
        """그 건의 것일 수 있는 런. 다른 건의 런이 섞여 있을 수 있다."""
        ...

    async def delete(self, trace_ids: list[str]) -> None: ...


class TraceDeleter(Protocol):
    async def delete(
        self, req: TraceDeletionRequest, call: InternalCall
    ) -> TraceDeletionResponse: ...


def in_scope(metadata: dict[str, Any], scope: Scope) -> bool:
    """회사와 건이 모두 같을 때만. 하나라도 없으면 지우지 않는다."""
    company, handover = metadata.get("companyId"), metadata.get("handoverId")
    return (
        company is not None
        and handover is not None
        and str(company) == scope.company_id
        and str(handover) == scope.handover_id
    )


class LangSmithTraceDeleter:
    """전체 시간 제한을 넘기면 LANGSMITH_TIMEOUT."""

    def __init__(self, store: TraceStore, timeout_seconds: float):
        self._store = store
        self._timeout = timeout_seconds

    async def delete(
        self, req: TraceDeletionRequest, call: InternalCall
    ) -> TraceDeletionResponse:
        try:
            count = await asyncio.wait_for(self._delete(req.scope), self._timeout)
        except TimeoutError as e:
            raise AiServerError(
                ErrorCode.LANGSMITH_TIMEOUT, f"{self._timeout}초 안에 끝나지 않음"
            ) from e
        logger.info(
            "회사 %s 건 %s LangSmith 트레이스 %d개 삭제 접수 (trace %s)",
            req.scope.company_id,
            req.scope.handover_id,
            count,
            call.trace_id,
        )
        return TraceDeletionResponse(deleted_count=count)

    async def _delete(self, scope: Scope) -> int:
        # 다 찾은 뒤에 지운다. 지우면서 다음 쪽을 읽으면 빠지는 것이 생길 수 있다
        found: dict[str, None] = {}  # 한 트레이스에 런이 여러 개라 중복을 없앤다
        async for run in self._store.candidates(scope):
            if in_scope(run.metadata, scope):
                found[run.trace_id] = None
        ids = list(found)
        for i in range(0, len(ids), DELETE_BATCH):
            await self._store.delete(ids[i : i + DELETE_BATCH])
        return len(ids)


class FakeTraceDeleter:
    """FAKE_AI=true 이고 LangSmith 키가 없을 때. 남긴 기록이 없으므로 0."""

    async def delete(
        self, req: TraceDeletionRequest, call: InternalCall
    ) -> TraceDeletionResponse:
        return TraceDeletionResponse(deleted_count=0)


class LangSmithTraceStore:
    """langsmith SDK 로 찾고 지운다."""

    def __init__(self, settings: Settings):
        if settings.langsmith_api_key is None:
            raise AiServerError(
                ErrorCode.LANGSMITH_UNAVAILABLE, "LANGSMITH_API_KEY 없음"
            )
        from langsmith import Client

        self._client = Client(
            api_url=settings.langsmith_endpoint,
            api_key=settings.langsmith_api_key.get_secret_value(),
            timeout_ms=int(settings.langsmith_timeout_seconds * 1000),
            auto_batch_tracing=False,
        )
        self._project = settings.langsmith_project
        self._project_id: str | None = None

    async def _find_project(self) -> str | None:
        """프로젝트가 없으면 None. 아직 남긴 기록이 없는 것이므로 새로 만들지 않는다."""
        if self._project_id is None:
            # 처음 꺼낼 때 SDK 가 서버 버전을 동기로 읽으므로 스레드에서 꺼낸다
            sessions = await langsmith_guard(
                asyncio.to_thread(lambda: self._client.sessions)
            )
            try:
                async for project in sessions.list_v2(name=self._project):
                    if project.name == self._project:
                        self._project_id = str(project.id)
                        break
            except Exception as e:
                raise to_langsmith_error(e) from e
        return self._project_id

    async def candidates(self, scope: Scope) -> AsyncIterator[TracedRun]:
        project_id = await self._find_project()
        if project_id is None:
            return
        runs = await langsmith_guard(asyncio.to_thread(lambda: self._client.runs))
        try:
            async for run in runs.query_v2(
                project_ids=[project_id],
                # 건 ID 는 숫자만 통과한 값이다 (BIGINT_ID)
                filter=(
                    'and(eq(metadata_key, "handoverId"), '
                    f'eq(metadata_value, "{scope.handover_id}"))'
                ),
                min_start_time=SEARCH_FROM,
                selects=["TRACE_ID", "METADATA"],
                page_size=PAGE_SIZE,
            ):
                if run.trace_id:
                    yield TracedRun(run.trace_id, dict(run.metadata or {}))
        except Exception as e:
            raise to_langsmith_error(e) from e

    async def delete(self, trace_ids: list[str]) -> None:
        # SDK 에 트레이스 삭제 메서드가 없어 공식 API 를 직접 부른다
        body = json.dumps({"session_id": self._project_id, "trace_ids": trace_ids})
        await langsmith_guard(
            asyncio.to_thread(
                self._client.request_with_retries,
                "POST",
                "/api/v1/runs/delete",
                request_kwargs={
                    "data": body,
                    "headers": {"Content-Type": "application/json"},
                },
            )
        )


_store: LangSmithTraceStore | None = None


def get_trace_deleter() -> TraceDeleter:
    settings = get_settings()
    if settings.langsmith_api_key is None and settings.fake_ai:
        return FakeTraceDeleter()
    global _store
    if _store is None:  # 클라이언트·프로젝트 ID 를 재사용한다
        _store = LangSmithTraceStore(settings)
    return LangSmithTraceDeleter(_store, settings.langsmith_timeout_seconds)
