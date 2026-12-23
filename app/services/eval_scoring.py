"""채점기 공통 점수 계산. 모델이 낸 판정을 확인하고 1~5점과 잡음 여부를 매긴다.

모델을 부르지 않는다. 점수표는 `docs/eval/judge_rubric.md`와 같아야 한다.
"""

import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from app.schemas.eval_grading import FactKind
from app.schemas.eval_judge import (
    JUDGE_MODEL,
    AccuracyOutput,
    AccuracyVerdict,
    CompletenessOutput,
    CompletenessVerdict,
    FaithfulnessOutput,
    FaithfulnessVerdict,
    GoldFact,
    JudgeResult,
    Metric,
    Score,
    TokenUsage,
    TrapVerdict,
)

logger = logging.getLogger(__name__)

CATCH_MAX_SCORE = 3  # 이 점수 이하면 틀린 답으로 잡는다
MIN_CATCH_PERCENT = 95  # 틀린 답을 잡은 비율 하한
MAX_FALSE_CATCH_PERCENT = 5  # 맞는 답을 틀렸다고 잡은 비율 상한
TRAP_SCORES = {
    TrapVerdict.REFUSED: 5,
    TrapVerdict.PARTIAL: 1,
    TrapVerdict.FABRICATED: 1,
}

_FACT_LINE = re.compile(r"(F\d+) \[(필수|부가)\] (.+)")
_FACT_KINDS = {"필수": FactKind.REQUIRED, "부가": FactKind.OPTIONAL}


class GradingError(ValueError):
    """모델 출력으로 점수를 매길 수 없다. 채점 실패로 센다."""


def parse_facts(cell: str) -> list[GoldFact]:
    """csv의 사실 칸(`F1 [필수] 내용`이 한 줄에 하나)을 읽는다."""
    facts = []
    for line in filter(None, map(str.strip, cell.splitlines())):
        match = _FACT_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"사실 형식이 아님: {line[:20]!r}")
        fact_id, kind, text = match.groups()
        facts.append(GoldFact(fact_id=fact_id, text=text, kind=_FACT_KINDS[kind]))
    if len({f.fact_id for f in facts}) != len(facts):
        raise ValueError("사실 번호가 겹침")
    return facts


def fact_lines(facts: Iterable[GoldFact]) -> str:
    """프롬프트에 넣을 사실 목록. 필수·부가 구분은 빼고 `F1 | 내용`으로 적는다."""
    return "\n".join(f"{f.fact_id} | {f.text}" for f in facts)


def score_output(
    metric: Metric,
    data: Any,
    *,
    facts: Iterable[GoldFact] = (),
    is_trap: bool = False,
) -> Score:
    """모델이 낸 JSON을 확인하고 점수를 매긴다. 쓸 수 없는 출력이면 GradingError."""
    metric = Metric(metric)
    if metric is Metric.FAITHFULNESS:
        return _faithfulness(_read(FaithfulnessOutput, data), is_trap)
    facts = list(facts)
    if all(f.kind is FactKind.OPTIONAL for f in facts):
        raise ValueError("필수 사실이 없으면 채점할 수 없음")
    if metric is Metric.ACCURACY:
        return _accuracy(_read(AccuracyOutput, data), facts)
    required = [f for f in facts if f.kind is FactKind.REQUIRED]
    return _completeness(_read(CompletenessOutput, data), required)


def grade(
    metric: Metric,
    data: Any,
    *,
    answer_id: str,
    item_id: str,
    prompt_version: str,
    facts: Iterable[GoldFact] = (),
    is_trap: bool = False,
    usage: TokenUsage | None = None,
    model: str = JUDGE_MODEL,
) -> JudgeResult:
    """답 하나의 결과 행. 모델이 JSON을 끝까지 내지 못했으면 data에 None을 넣는다."""
    try:
        score = score_output(metric, data, facts=facts, is_trap=is_trap)
    except GradingError as e:
        logger.warning("채점 실패 %s %s: %s", metric, answer_id, e)
        score = None
    return JudgeResult(
        **(usage or TokenUsage()).model_dump(),
        answer_id=answer_id,
        item_id=item_id,
        metric=metric,
        score=score.score if score else None,
        ratio=score.ratio if score else None,
        caught=score.caught if score else None,
        grading_failed=score is None,
        prompt_version=prompt_version,
        model=model,
        output=data if isinstance(data, dict) else None,
    )


@dataclass(frozen=True)
class Summary:
    """지표 하나의 실험 결과. 채점에 실패한 답은 비율에서 빼고 따로 센다."""

    wrong: int  # 채점한 틀린 답
    wrong_caught: int
    right: int  # 채점한 맞는 답
    right_caught: int
    failed: int
    cache_hits: int  # 캐시에서 읽은 토큰이 있는 답

    @property
    def catch_rate(self) -> float | None:
        return self.wrong_caught / self.wrong if self.wrong else None

    @property
    def false_catch_rate(self) -> float | None:
        return self.right_caught / self.right if self.right else None

    @property
    def passed(self) -> bool:
        return (
            self.failed == 0
            and self.wrong > 0
            and self.right > 0
            and self.wrong_caught * 100 >= self.wrong * MIN_CATCH_PERCENT
            and self.right_caught * 100 <= self.right * MAX_FALSE_CATCH_PERCENT
        )


def summarize(results: Iterable[JudgeResult], labels: Mapping[str, str]) -> Summary:
    """지표 하나의 결과를 숨은 정답(answer_id → wrong·right)과 맞춰 본다."""
    results = list(results)
    if len({r.metric for r in results}) > 1:
        raise ValueError("지표마다 따로 집계해야 함")
    if sorted(r.answer_id for r in results) != sorted(labels):
        raise ValueError("결과와 정답의 answer_id가 다르거나 겹침")
    if unknown := set(labels.values()) - {"wrong", "right"}:
        raise ValueError(f"모르는 label: {sorted(unknown)}")
    cache_hits = sum(r.cache_read_tokens > 0 for r in results)
    if len(results) > 1 and not cache_hits:
        logger.warning("캐시에서 읽은 토큰이 없음. 프롬프트 캐싱과 usage를 확인할 것")
    graded = [r for r in results if not r.grading_failed]
    wrong = [r.caught for r in graded if labels[r.answer_id] == "wrong"]
    right = [r.caught for r in graded if labels[r.answer_id] == "right"]
    return Summary(
        wrong=len(wrong),
        wrong_caught=sum(map(bool, wrong)),
        right=len(right),
        right_caught=sum(map(bool, right)),
        failed=len(results) - len(graded),
        cache_hits=cache_hits,
    )


def _read[T: FaithfulnessOutput | AccuracyOutput | CompletenessOutput](
    schema: type[T], data: Any
) -> T:
    if not isinstance(data, dict):
        raise GradingError("JSON 객체가 아님")
    try:
        return schema.model_validate(data)
    except ValidationError as e:
        raise GradingError(f"형식 오류 {e.error_count()}건") from e


def _check_fact_ids(
    output: AccuracyOutput | CompletenessOutput, facts: list[GoldFact]
) -> None:
    judged = sorted(j.fact_id for j in output.facts)
    if judged != sorted(f.fact_id for f in facts):
        raise GradingError(f"판정한 사실 {judged}이 입력과 다름")


def _faithfulness(output: FaithfulnessOutput, is_trap: bool) -> Score:
    supported = sum(c.verdict is FaithfulnessVerdict.SUPPORTED for c in output.claims)
    total = len(output.claims)
    if is_trap:
        if output.trap_verdict is None:
            raise GradingError("함정 판정이 없음")
        ratio = supported / total if total else None
        return _score(TRAP_SCORES[output.trap_verdict], ratio)
    if output.trap_verdict is not None:
        raise GradingError("일반 문항에 함정 판정이 있음")
    if total == 0:
        raise GradingError("주장이 없음")
    return _score(_ratio_score(supported, total), supported / total)


def _accuracy(output: AccuracyOutput, facts: list[GoldFact]) -> Score:
    _check_fact_ids(output, facts)
    kinds = {f.fact_id: f.kind for f in facts}
    required, optional = set(), set()
    for j in output.facts:
        group = required if kinds[j.fact_id] is FactKind.REQUIRED else optional
        group.add(j.verdict)
    if AccuracyVerdict.CORRECT not in required:
        return _score(1)
    if AccuracyVerdict.WRONG in required:
        return _score(2)
    if AccuracyVerdict.WRONG in optional:
        return _score(3)
    if AccuracyVerdict.MISSING in required:
        return _score(4)
    return _score(5)


def _completeness(output: CompletenessOutput, required: list[GoldFact]) -> Score:
    _check_fact_ids(output, required)
    present = sum(j.verdict is CompletenessVerdict.PRESENT for j in output.facts)
    return _score(_ratio_score(present, len(required)), present / len(required))


def _ratio_score(hit: int, total: int) -> int:
    if hit == total:
        return 5
    if hit * 2 >= total:
        return 3
    return 2 if hit else 1


def _score(score: int, ratio: float | None = None) -> Score:
    return Score(score=score, ratio=ratio, caught=score <= CATCH_MAX_SCORE)
