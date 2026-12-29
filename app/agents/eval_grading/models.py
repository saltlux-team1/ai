"""평가 채점의 내부 데이터 타입 (IAPI-009)."""

from dataclasses import dataclass

from app.schemas.eval_grading import EvalGradingRequest, FactKind


@dataclass(frozen=True)
class GradingFact:
    """채점할 사실 하나."""

    kind: FactKind
    text: str


def to_grading_facts(request: EvalGradingRequest) -> list[GradingFact]:
    """판정 순서대로 늘어놓는다: 필수 사실, 부가 사실. 각각 요청 순서를 지킨다."""
    required = [GradingFact(FactKind.REQUIRED, text) for text in request.required_facts]
    optional = [GradingFact(FactKind.OPTIONAL, text) for text in request.optional_facts]

    return required + optional
