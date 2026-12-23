"""
IAPI-005 보완 질문 만들기의 요청·응답 JSON 형태를 정의
"""

from typing import Literal

from pydantic import Field, model_serializer

from app.schemas.common import BIGINT_ID, AiCall, CamelModel, RequestModel, Scope, ToolCall


# 값이 비어 있는 필수 작업본 항목
class EmptyItem(RequestModel):
    work_item_id: str = Field(pattern=BIGINT_ID)    # 작업본 항목 ID
    question_id: str = Field(pattern=BIGINT_ID)     # 양식 문항 ID
    name: str = Field(min_length=1)                 # 문항 이름


# 반려 때 이미 글이 있는 작업본 항목
class FilledItem(RequestModel):
    work_item_id: str = Field(pattern=BIGINT_ID)
    question_id: str = Field(pattern=BIGINT_ID)
    name: str = Field(min_length=1)
    content: str = Field(min_length=1)              # 현재 작성된 내용


# 전체 요청
class FollowupRequest(RequestModel):
    scope: Scope
    empty_items: list[EmptyItem]                                # 반려면 빈 배열 허용
    rejection_reason: str | None = Field(min_length=1)          # 필드는 필수, 반려가 아니면 null
    filled_items: list[FilledItem] = Field(default_factory=list)  # 반려일 때만


# 항목 하나의 결과. fill이면 content+sourceChunkIds, ask면 question만 내보낸다
class FollowupResultResponse(CamelModel):
    work_item_id: str
    action: Literal["fill", "ask"]
    content: str | None = None
    source_chunk_ids: list[str] | None = None
    question: str | None = None

    @model_serializer(mode="wrap")
    def drop_unused_fields(self, handler):
        return {key: value for key, value in handler(self).items() if value is not None}


# 전체 응답
class FollowupResponse(CamelModel):
    conversation_id: str
    results: list[FollowupResultResponse]   # 결과가 없는 항목도 있다(충돌 생략)
    ai_calls: list[AiCall]
    tool_calls: list[ToolCall]
