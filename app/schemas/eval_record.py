"""LangSmith 평가 기록 요청과 응답 DTO (IAPI-010).

Spring JOB-10과 JOB-11이 평가 실행 하나를 끝낸 뒤 확정한 결과를 그대로 보낸다.
"""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import BIGINT_ID, CamelModel, RequestModel, Scope
from app.schemas.eval_grading import FactJudgement


class RunPurpose(StrEnum):
    DEV = "dev"  # 개발용 골든셋
    TEST = "test"  # 시험용 골든셋


class RunSearchMode(StrEnum):
    GRAPH = "graph"
    COMPARE = "compare"  # graph와 vector를 같은 문항으로 견줌


class ItemSearchMode(StrEnum):
    GRAPH = "graph"
    VECTOR = "vector"


class ItemResult(StrEnum):
    """eval_results.result. 기록은 모든 문항을 처리한 뒤에만 하므로 pending은 없다."""

    GRADED = "graded"
    ERROR = "error"


class Span(BaseModel):
    """근거 조각 위치. DB(evidence_spans·evidence)와 같은 snake_case 이름을 쓴다."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)


class RetrievedSpan(BaseModel):
    """검색한 조각 위치. 승인본 항목처럼 위치가 없으면 모두 null이고 순위 자리만 지킨다."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str | None
    start_char: int | None = Field(ge=0)
    end_char: int | None = Field(ge=0)


class ModeSummary(RequestModel):
    """검색 방식 하나의 집계. 채점한 문항이 없으면 지표는 null."""

    search_mode: ItemSearchMode
    accuracy: float | None = Field(ge=0, le=1)
    recall_at5: float | None = Field(ge=0, le=1)
    precision_at5: float | None = Field(ge=0, le=1)
    mrr: float | None = Field(ge=0, le=1)
    graded_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    cost_usd: float = Field(ge=0)


class RecordItem(RequestModel):
    """결과 행(eval_results) 하나."""

    result_id: str = Field(pattern=BIGINT_ID)
    search_mode: ItemSearchMode
    question: str
    expected_answer: str
    answer: str | None  # 답을 못 받은 오류 문항은 null
    result: ItemResult
    score: int | None = Field(ge=1, le=5)  # graded일 때만
    fact_judgements: list[FactJudgement]
    evidence_spans: list[Span]  # 골든셋 정답 구간 사본
    evidence: list[RetrievedSpan]  # 검색한 조각 위치 (순위순)


class EvalRecordRequest(RequestModel):
    scope: Scope  # 평가 전용 회사·건
    run_id: str = Field(pattern=BIGINT_ID)  # eval_runs.id
    record_id: UUID  # eval_runs.langsmith_record_id. 다시 기록할 때도 같은 값
    purpose: RunPurpose
    search_mode: RunSearchMode
    started_at: datetime
    modes: list[ModeSummary] = Field(min_length=1)
    items: list[RecordItem]


class EvalRecordResponse(CamelModel):
    url: str  # eval_runs.langsmith_url 에 저장한다
