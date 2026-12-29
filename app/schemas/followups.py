"""보완 질문 만들기 요청과 응답 (IAPI-005)."""

from typing import Any, Literal

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer

from app.schemas.common import (
    BIGINT_ID,
    AiCall,
    CamelModel,
    RequestModel,
    Scope,
    ToolCall,
)


class EmptyItem(RequestModel):
    """값이 비어 있는 필수 작업본 항목."""

    work_item_id: str = Field(pattern=BIGINT_ID)
    question_id: str = Field(pattern=BIGINT_ID)
    name: str = Field(min_length=1)


class FilledItem(RequestModel):
    """반려 때 이미 글이 있는 작업본 항목."""

    work_item_id: str = Field(pattern=BIGINT_ID)
    question_id: str = Field(pattern=BIGINT_ID)
    name: str = Field(min_length=1)
    content: str = Field(min_length=1)


class FollowupRequest(RequestModel):
    scope: Scope
    empty_items: list[EmptyItem]  # 반려면 빈 배열일 수 있다
    rejection_reason: str | None = Field(min_length=1)  # 필수. 반려가 아니면 null
    filled_items: list[FilledItem] = Field(default_factory=list)  # 반려일 때만


class FollowupResultResponse(CamelModel):
    """항목 하나의 결과. fill이면 content와 sourceChunkIds, ask면 question만 내보낸다."""

    work_item_id: str
    action: Literal["fill", "ask"]
    content: str | None = None
    source_chunk_ids: list[str] | None = None
    question: str | None = None

    @model_serializer(mode="wrap")
    def drop_unused_fields(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        return {key: value for key, value in handler(self).items() if value is not None}


class FollowupResponse(CamelModel):
    conversation_id: str
    results: list[FollowupResultResponse]  # 근거가 충돌한 항목은 빠진다
    ai_calls: list[AiCall]
    tool_calls: list[ToolCall]
