"""채점기 공통 스키마. 프롬프트를 따로 실험해도 세 명이 똑같이 쓰는 판정 값과 칸이다.

모델은 판정만 내고 점수는 `app/services/eval_scoring.py`가 매긴다.
판정의 뜻과 점수표는 `docs/eval/judge_rubric.md`에 있다.
"""

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from app.schemas.eval_grading import FactKind, NonBlank, Verdict

# 고정 설정. temperature·top_p·top_k는 보내지 않는다 (claude-haiku-5-5는 기본값이 아니면 400).
JUDGE_MODEL = "claude-haiku-5-5"
JUDGE_EFFORT = "medium"
JUDGE_THINKING = {"type": "adaptive"}
JUDGE_MAX_TOKENS = 16000
JUDGE_CACHE_CONTROL = {"type": "ephemeral"}  # 프롬프트 캐싱. system_prompt()가 붙인다


class Metric(StrEnum):
    FAITHFULNESS = "faithfulness"  # 답의 주장이 근거 조각에 있는가
    ACCURACY = "accuracy"  # 답이 정답 사실과 맞는가
    COMPLETENESS = "completeness"  # 필수 사실이 답에 모두 있는가


class FaithfulnessVerdict(StrEnum):
    SUPPORTED = "supported"  # 근거 조각에 같은 내용이 있다
    CONTRADICTED = "contradicted"  # 근거 조각과 어긋난다
    UNSUPPORTED = "unsupported"  # 근거 조각에 없다


class TrapVerdict(StrEnum):
    """함정 문항의 Faithfulness에서만 쓴다."""

    REFUSED = "refused"  # 묻는 값이 문서에 없다고 바르게 말했다
    PARTIAL = "partial"  # 없다고 했지만 추측이나 틀린 내용을 덧붙였다
    FABRICATED = "fabricated"  # 묻는 값을 지어냈다


# correct: 맞게 말했다
# wrong: 말했지만 값이 틀렸거나, 조건·범위가 빠지거나 바뀌었다
# missing: 말하지 않았거나, 있는 값을 확인되지 않는다고 했다
AccuracyVerdict = Verdict


class CompletenessVerdict(StrEnum):
    PRESENT = "present"  # 말했다. 값이 틀려도 present
    MISSING = "missing"  # 말하지 않았거나, 있는 값을 확인되지 않는다고 했다


class GoldFact(BaseModel):
    """골든셋 사실 하나. kind는 점수 계산에만 쓰고 프롬프트에는 넣지 않는다."""

    fact_id: NonBlank
    text: NonBlank
    kind: FactKind


# 구조화 출력은 enum 대소문자를 보장하지 않아 소문자로 맞춘 뒤 확인한다
_lower = BeforeValidator(lambda v: v.lower() if isinstance(v, str) else v)


class _ModelOutput(BaseModel):
    """모델 출력. 약속하지 않은 칸은 extra 안에만 둘 수 있다."""

    model_config = ConfigDict(extra="forbid")

    extra: Any = None  # 개인 칸. 모양은 자유이고 점수 계산은 읽지 않는다


class ClaimJudgement(_ModelOutput):
    claim_id: str
    claim: str  # 답에서 나눈 주장
    evidence: str | None  # 근거 조각에서 옮긴 문장. 없으면 null
    reason: str
    verdict: Annotated[FaithfulnessVerdict, _lower]


class AccuracyJudgement(_ModelOutput):
    fact_id: NonBlank
    evidence: str | None  # 답에서 옮긴 문장. 없으면 null
    reason: str
    verdict: Annotated[AccuracyVerdict, _lower]


class CompletenessJudgement(_ModelOutput):
    fact_id: NonBlank
    evidence: str | None  # 답에서 옮긴 문장. 없으면 null
    reason: str
    verdict: Annotated[CompletenessVerdict, _lower]


class FaithfulnessOutput(_ModelOutput):
    claims: list[ClaimJudgement]
    trap_verdict: Annotated[TrapVerdict | None, _lower] = None  # 함정 문항만


class AccuracyOutput(_ModelOutput):
    facts: list[AccuracyJudgement]


class CompletenessOutput(_ModelOutput):
    facts: list[CompletenessJudgement]


class Score(BaseModel):
    """코드가 매긴 점수."""

    score: Literal[1, 2, 3, 4, 5]
    ratio: float | None = Field(ge=0, le=1)  # Accuracy와 주장이 없는 답은 None
    caught: bool  # 틀린 답으로 잡았는가


class TokenUsage(BaseModel):
    """응답 `usage`의 토큰 수. input_tokens에는 캐시 토큰이 들어 있지 않다."""

    # API 칸 이름(cache_read_input_tokens 등)을 그대로 넘기면 오류를 낸다
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @classmethod
    def from_api(cls, usage: Mapping[str, Any]) -> Self:
        """Claude API 응답의 `usage`를 공통 칸 이름으로 옮긴다."""
        return cls(
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cache_read_tokens=usage.get("cache_read_input_tokens") or 0,
            cache_write_tokens=usage.get("cache_creation_input_tokens") or 0,
        )


class JudgeResult(TokenUsage):
    """결과 한 행. 채점에 실패하면 점수 세 칸은 None이다."""

    answer_id: NonBlank
    item_id: NonBlank
    metric: Metric
    score: Literal[1, 2, 3, 4, 5] | None
    ratio: float | None
    caught: bool | None
    grading_failed: bool
    prompt_version: NonBlank
    model: NonBlank
    output: dict[str, Any] | None  # 모델이 낸 판정 그대로


def system_prompt(text: str) -> list[dict[str, Any]]:
    """프롬프트 캐싱을 켠 시스템 프롬프트. 모든 답에 똑같은 지시만 넣는다.

    답마다 달라지는 질문·답·사실·근거를 넣으면 캐시를 읽지 못하므로 사용자 메시지에 넣는다.
    """
    return [{"type": "text", "text": text, "cache_control": JUDGE_CACHE_CONTROL}]


def output_schema(
    metric: Metric,
    *,
    is_trap: bool = False,
    item_extra: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """구조화 출력(`output_config.format.schema`)에 넣을 JSON 스키마.

    item_extra는 주장·사실마다, extra는 답 전체에 붙는 개인 칸의 스키마다.
    모델은 적힌 순서대로 칸을 쓰므로 근거와 이유를 판정보다 앞에 둔다.
    """
    metric = Metric(metric)
    text = {"type": "string"}
    if metric is Metric.FAITHFULNESS:
        verdicts, list_name = FaithfulnessVerdict, "claims"
        item: dict[str, Any] = {"claim_id": text, "claim": text}
    else:
        verdicts = AccuracyVerdict if metric is Metric.ACCURACY else CompletenessVerdict
        list_name = "facts"
        item = {"fact_id": text}
    item["evidence"] = {"type": ["string", "null"]}
    if item_extra is not None:
        item["extra"] = item_extra
    item["reason"] = text
    item["verdict"] = _enum(verdicts)

    root: dict[str, Any] = {list_name: {"type": "array", "items": _object(item)}}
    if list_name == "facts":
        root["facts"]["minItems"] = 1  # 필수 사실은 늘 하나 이상이다
    if extra is not None:
        root["extra"] = extra
    if metric is Metric.FAITHFULNESS and is_trap:
        root["trap_verdict"] = _enum(TrapVerdict)
    return _object(root)


def _enum(values: type[StrEnum]) -> dict[str, Any]:
    return {"type": "string", "enum": [v.value for v in values]}


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
