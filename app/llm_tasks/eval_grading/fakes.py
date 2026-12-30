"""키 없이 쓰는 평가 채점 (IAPI-009, FAKE_AI=true)."""

from app.core.security import InternalCall
from app.llm_tasks.eval_grading.models import GradingFact, to_grading_facts
from app.schemas.eval_grading import (
    EvalGradingRequest,
    EvalGradingResponse,
    FactJudgement,
    FactKind,
    Verdict,
)


class FakeGrader:
    """사실 글자가 답에 있으면 맞음, 없으면 빠짐. 점수는 맞은 필수 사실 비율로 매긴다."""

    async def grade(
        self, request: EvalGradingRequest, call: InternalCall
    ) -> EvalGradingResponse:
        judgements = [
            _judge(fact, request.answer) for fact in to_grading_facts(request)
        ]

        return EvalGradingResponse(
            fact_judgements=judgements, score=_calculate_score(judgements), ai_calls=[]
        )


def _judge(fact: GradingFact, answer: str) -> FactJudgement:
    is_included = fact.text.casefold() in answer.casefold()

    return FactJudgement(
        kind=fact.kind,
        fact=fact.text,
        verdict=Verdict.CORRECT if is_included else Verdict.MISSING,
    )


def _calculate_score(judgements: list[FactJudgement]) -> int:
    required = [
        judgement for judgement in judgements if judgement.kind is FactKind.REQUIRED
    ]
    correct_count = sum(judgement.verdict is Verdict.CORRECT for judgement in required)

    return 1 + round(4 * correct_count / len(required))
