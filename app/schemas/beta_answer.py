"""베타봇 답 만들기 (IAPI-007) 요청, 응답."""

from enum import StrEnum

from pydantic import Field, field_validator

from app.core.config import get_settings
from app.schemas.common import (
    AiCall,
    CamelModel,
    EvidenceRef,
    RequestModel,
    Scope,
    ToolCall,
)

# ====================================
# 요청
# ====================================


class HistoryTurn(RequestModel):
    """같은 대화의 앞 질문과 답."""

    question: str
    answer: str


class BetaAnswerRequest(RequestModel):
    scope: Scope
    question: str = Field(min_length=1)
    history: list[HistoryTurn]  # 평가에는 빈 목록

    @field_validator("question")
    @classmethod
    def question_not_blank_and_short(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("blank")

        # 길이 상한은 구현 담당자가 정함. 화면 API QUESTION_TOO_LONG도 같은 값을 쓴다
        if len(question) > get_settings().beta_question_max_chars:
            raise ValueError("too_long")

        return question


# ====================================
# 응답
# ====================================


class Verdict(StrEnum):
    ANSWERED = "answered"  # 답함: 답과 근거
    UNKNOWN = "unknown"  # 모름: 업무 질문인데 근거 없음 → B에게 문의할지 물음
    OUT_OF_SCOPE = "out_of_scope"  # 업무 밖: 안내만, 문의 권하지 않음


class Conflict(CamelModel):
    """근거끼리 값이 다를 때, 답에 안 쓴 다른 값 (SFR-047)."""

    value: str
    evidence: list[EvidenceRef]


class RetrievedEvidence(EvidenceRef):
    """검색된 근거와 원본 자료에서의 위치. 평가가 검색 지표를 계산할 때 쓴다 (JOB-10)."""

    # 승인본 항목은 원본 자료에서 자른 글이 아니라 위치가 없다
    doc_id: str | None
    start_char: int | None
    end_char: int | None


class BetaAnswerResponse(CamelModel):
    conversation_id: str
    verdict: Verdict
    answer: str | None  # 모름, 업무 밖이면 None
    evidence: list[EvidenceRef]  # 답에 쓴 근거
    retrieved_evidence: list[RetrievedEvidence]  # 모델에 넘긴 근거 전체 (순위순)
    conflicts: list[Conflict]
    ai_calls: list[AiCall]
    tool_calls: list[ToolCall]
