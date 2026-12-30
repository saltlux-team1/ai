"""평가 채점 모델의 출력 형식과 검증 (IAPI-009)."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.exceptions import AiServerError, ErrorCode
from app.llm_tasks.eval_grading.models import GradingFact
from app.schemas.eval_grading import FactJudgement, Verdict


class JudgementOutput(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    index: int
    verdict: Verdict = Field(strict=False)  # strict면 문자열을 enum으로 바꾸지 못한다


class GradingOutput(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    judgements: list[JudgementOutput]
    score: int = Field(ge=1, le=5)


def validate_grading_output(
    data: dict[str, Any] | None, facts: list[GradingFact]
) -> GradingOutput:
    """사실마다 판정이 하나씩 있고 점수가 1~5 정수인지 확인한다. 아니면 AI_OUTPUT_INVALID."""
    if data is None:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="JSON 객체가 아님")

    try:
        output = GradingOutput.model_validate(data)
    except ValidationError as e:
        raise AiServerError(
            ErrorCode.AI_OUTPUT_INVALID, detail=f"형식 오류 {e.error_count()}건"
        ) from e

    indexes = [judgement.index for judgement in output.judgements]
    if sorted(indexes) != list(range(len(facts))):
        raise AiServerError(
            ErrorCode.AI_OUTPUT_INVALID,
            detail=f"판정 번호 {indexes} ≠ 사실 {len(facts)}개",
        )

    return output


def to_fact_judgements(
    output: GradingOutput, facts: list[GradingFact]
) -> list[FactJudgement]:
    """모델이 판정을 어떤 순서로 주든 사실 순서로 돌려준다."""
    verdicts = {judgement.index: judgement.verdict for judgement in output.judgements}

    return [
        FactJudgement(kind=fact.kind, fact=fact.text, verdict=verdicts[index])
        for index, fact in enumerate(facts)
    ]
