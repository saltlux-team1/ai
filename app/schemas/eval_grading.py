"""평가 채점 요청과 응답 DTO (IAPI-009)."""

from enum import StrEnum
from typing import Annotated

from pydantic import Field, StringConstraints

from app.schemas.common import BIGINT_ID, AiCall, CamelModel, RequestModel, Scope

# 앞뒤 공백을 빼고 한 글자 이상
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class FactKind(StrEnum):
    REQUIRED = "required"  # 필수 사실
    OPTIONAL = "optional"  # 부가 사실


class Verdict(StrEnum):
    """사실별 판정 (DEC-033)."""

    CORRECT = "correct"  # 맞음: 답에 사실이 맞게 들어 있다
    MISSING = "missing"  # 빠짐: 답에 사실이 없다
    WRONG = "wrong"  # 틀림: 답이 사실과 어긋난다


class EvalGradingRequest(RequestModel):
    """JOB-10이 문항·검색 방식마다 한 번 보낸다. 질문·사실은 실행 시작 때 고정한 값이다."""

    scope: Scope  # 평가 전용 회사·건
    run_id: str = Field(pattern=BIGINT_ID)  # eval_runs.id
    result_id: str = Field(pattern=BIGINT_ID)  # eval_results.id (호출 기록 참조에 쓴다)
    question: NonBlank
    expected_answer: NonBlank
    required_facts: list[NonBlank] = Field(min_length=1)
    optional_facts: list[NonBlank] = Field(default_factory=list)
    answer: NonBlank  # 베타봇 답 (IAPI-007)


class FactJudgement(CamelModel):
    kind: FactKind
    fact: str
    verdict: Verdict


class EvalGradingResponse(CamelModel):
    """필수 사실 → 부가 사실 순서로 요청과 같은 순서의 판정과 정수 1~5점."""

    fact_judgements: list[FactJudgement]
    score: int = Field(ge=1, le=5)
    ai_calls: list[AiCall]  # 백엔드가 ai_calls(TBL-030)에 저장하고 비용을 더한다
