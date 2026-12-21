"""
IAPI-004 AI 초안 쓰기의 요청·응답 JSON 형태를 정의
"""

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


# 초안을 작성할 문항 하나
class DraftQuestion(RequestModel):
    question_id: str = Field(pattern=BIGINT_ID)     # 문항ID
    section: str | None = None                      # 섹션
    name: str = Field(min_length=1)                 # 이름
    required: bool                                  # 필수 여부

# 확정된 값 하나
class ConfirmedValue(RequestModel):
    question_id: str | None = Field(default=..., pattern=BIGINT_ID)
    value: str                      # 값
    decided_on: date | None         # 결정 날짜
    source_chunk_ids: list[str]     # 출처 청크 ID


# 전체 요청
class DraftRequest(RequestModel):
    scope: Scope                            # 작업범위
    questions: list[DraftQuestion]          # 작성할 문항 목록
    confirmed_values: list[ConfirmedValue]  # 확정값 목록

# 문항 하나의 결과 
class DraftAnswerResponse(CamelModel):
    question_id: str
    content: str | None          # 작성한 내용
    source_chunk_ids: list[str]  # 사용한 출처 청크 ID

# 전체 응답
class DraftResponse(CamelModel):
    conversation_id: str                    # 대화 ID
    answers: list[DraftAnswerResponse]      # 문항별 답변 목록
    ai_calls: list[AiCall]                  # LLM 호출 기록
    tool_calls: list[ToolCall]              # 도구 호출 기록
