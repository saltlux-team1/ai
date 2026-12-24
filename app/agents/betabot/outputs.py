"""베타봇 모델 출력 형식 (구조화 출력)"""

from typing import Literal

from pydantic import BaseModel, Field


# prepare 결과
class QueryPlanOutput(BaseModel):
    """질문 판정과 첫 검색 문장."""

    in_scope: bool
    search_query: str


class ConflictOutput(BaseModel):
    value: str
    evidence_ids: list[str]


# 최종 답. validate_output 에서 근거 ID 를 다시 검사한다
class AnswerOutput(BaseModel):
    """최종 판정과 답."""

    verdict: Literal["answered", "unknown", "out_of_scope"]
    answer: str | None
    evidence_ids: list[str] = Field(description='답에 쓴 근거 id. 예: "chunk:7002"')
    conflicts: list[ConflictOutput]
