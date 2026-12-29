"""AI 초안 쓰기 요청과 응답 (IAPI-004)."""

from datetime import date

from pydantic import Field

from app.schemas.common import (
    BIGINT_ID,
    AiCall,
    CamelModel,
    RequestModel,
    Scope,
    ToolCall,
)


class DraftQuestion(RequestModel):
    """초안을 쓸 문항 하나."""

    question_id: str = Field(pattern=BIGINT_ID)
    section: str | None = None
    name: str = Field(min_length=1)
    required: bool


class ConfirmedValue(RequestModel):
    """이미 확정된 값 하나."""

    question_id: str | None = Field(default=..., pattern=BIGINT_ID)
    value: str
    decided_on: date | None
    source_chunk_ids: list[str]


class DraftRequest(RequestModel):
    scope: Scope
    questions: list[DraftQuestion]
    confirmed_values: list[ConfirmedValue]


class DraftAnswerResponse(CamelModel):
    """문항 하나의 결과."""

    question_id: str
    content: str | None  # 근거를 찾지 못했으면 null
    source_chunk_ids: list[str]


class DraftResponse(CamelModel):
    conversation_id: str
    answers: list[DraftAnswerResponse]  # 요청한 문항 순서
    ai_calls: list[AiCall]
    tool_calls: list[ToolCall]
