"""베타봇 모델 출력 형식 (구조화 출력)."""

from typing import Literal

from pydantic import BaseModel, Field

# 클래스 docstring은 스키마 설명으로 모델에 전달될 수 있어 함부로 바꾸지 않는다


class QueryPlanOutput(BaseModel):
    """질문 판정과 첫 검색 문장."""

    in_scope: bool
    search_query: str


class ConflictOutput(BaseModel):
    value: str
    evidence_ids: list[str]


class AnswerOutput(BaseModel):
    """최종 판정과 답."""

    verdict: Literal["answered", "unknown", "out_of_scope"]
    answer: str | None
    evidence_ids: list[str] = Field(description='답에 쓴 근거 id. 예: "chunk:7002"')
    conflicts: list[ConflictOutput]
