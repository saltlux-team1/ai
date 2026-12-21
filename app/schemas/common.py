"""여러 내부 API가 같이 쓰는 DTO. JSON 필드는 camelCase, 파이썬 속성은 snake_case."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

# PostgreSQL 양의 bigint ID를 10진수 문자열로 (화면 API의 BigintId와 같음)
BIGINT_ID = r"^[1-9][0-9]{0,18}$"


class CamelModel(BaseModel):
    """응답용 기본 모델. camelCase로 직렬화한다."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class RequestModel(CamelModel):
    """요청용 기본 모델. 계약에 없는 필드가 오면 422 INVALID_REQUEST."""

    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, extra="forbid"
    )


class Scope(RequestModel):
    """회사·건 범위. 둘 다 필수이고 X-Run-Scope와 대조한다(IS-36)."""

    company_id: str = Field(pattern=BIGINT_ID)
    handover_id: str = Field(pattern=BIGINT_ID)


class EvidenceKind(StrEnum):
    """근거 ID가 가리키는 대상 (IAPI-012 evidence.kind)."""

    CHUNK = "chunk"  # 자료 조각 (chunks.id)
    APPROVED_ITEM = "approved_item"  # 승인본 항목. 승인 그래프가 생긴 뒤
    # C 답변의 kind 이름은 API 명세에 아직 없음


class EvidenceRef(CamelModel):
    kind: EvidenceKind
    id: str


class AiCall(CamelModel):
    """외부 모델 호출 한 번의 기록. 백엔드가 ai_calls(TBL-030)에 저장한다."""

    call_ref: str
    purpose: str  # embedding | rerank | beta_answer 등
    model: str
    prompt_version: str  # 프롬프트가 없으면 "none"
    reasoning_setting: str  # 없으면 "none"
    sent_at: datetime
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    first_token_ms: int | None
    total_ms: int
    result: str  # success 등
    stop_reason: str | None
    trace_id: str


class ToolCall(CamelModel):
    """도구 호출 한 번의 기록. 백엔드가 ai_tool_calls(TBL-031)에 저장한다."""

    call_ref: str
    conversation_id: str
    tool_name: str  # find_evidence (IAPI-012)
    target_id: str | None  # 예: chunk:7002
    arguments: dict[str, Any]
    result: str
    called_at: datetime
