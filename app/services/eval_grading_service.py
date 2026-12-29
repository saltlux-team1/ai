"""IAPI-009 평가 채점. 베타봇 답을 골든셋 사실과 견줘 사실별 판정과 정수 1~5점을 매긴다 (DEC-033).

서비스 데이터는 바꾸지 않는다. 같은 요청을 다시 보내면 모델을 다시 부르고, 저장은 백엔드가 한 번만 한다.
"""

import asyncio
import json
import logging
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import Settings, get_settings
from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.schemas.common import AiCall
from app.schemas.eval_grading import (
    FactJudgement,
    FactKind,
    GradeRequest,
    GradeResponse,
    Verdict,
)
from app.shared.llm import JsonChat, JsonReply

logger = logging.getLogger(__name__)

PURPOSE = "eval_grading"
PROMPT_VERSION = "eval-grading-v1"

SYSTEM_PROMPT = """당신은 인수인계 질의응답 평가 채점자입니다.
질문, 기대 답, 사실 목록, 채점할 답을 받습니다. 사실마다 답을 견줘 하나로 판정하세요.
- correct: 답에 그 사실이 맞게 들어 있다 (표현이 달라도 뜻이 같으면 맞음)
- missing: 답에 그 사실이 없다
- wrong: 답이 그 사실과 어긋나는 내용을 말한다
그다음 답 전체를 정수 1~5점으로 매기세요.
- 5: 필수 사실이 모두 맞고 틀린 내용이 없다
- 4: 필수 사실이 대부분 맞고 틀린 내용이 없다
- 3: 필수 사실이 절반쯤 맞다
- 2: 필수 사실이 거의 없거나 틀린 내용이 있다
- 1: 필수 사실이 하나도 맞지 않거나 답이 질문과 상관없다
부가 사실은 점수를 조금 올릴 수 있지만 필수 사실을 대신하지 않습니다.
사실 목록에 없는 판정을 만들지 말고, 아래 JSON 객체 하나만 답하세요.
{"judgements": [{"index": 사실 번호, "verdict": "correct" | "missing" | "wrong"}, ...], "score": 1~5}"""


class Grader(Protocol):
    async def grade(self, req: GradeRequest, call: InternalCall) -> GradeResponse: ...


def facts_of(req: GradeRequest) -> list[tuple[FactKind, str]]:
    """판정 순서: 필수 사실 → 부가 사실 (요청 순서 그대로)."""
    return [(FactKind.REQUIRED, f) for f in req.required_facts] + [
        (FactKind.OPTIONAL, f) for f in req.optional_facts
    ]


def user_prompt(req: GradeRequest) -> str:
    facts = [
        {"index": i, "kind": kind.value, "fact": fact}
        for i, (kind, fact) in enumerate(facts_of(req))
    ]
    return json.dumps(
        {
            "question": req.question,
            "expectedAnswer": req.expected_answer,
            "facts": facts,
            "answer": req.answer,
        },
        ensure_ascii=False,
    )


class _Judgement(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    index: int
    verdict: Verdict = Field(strict=False)  # 문자열 → enum


class _Output(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    judgements: list[_Judgement]
    score: int = Field(ge=1, le=5)


def read_output(
    data: dict | None, facts: list[tuple[FactKind, str]]
) -> tuple[list[FactJudgement], int]:
    """모델 출력이 사실마다 판정 하나와 1~5 정수 점수를 줬는지 확인한다. 아니면 AI_OUTPUT_INVALID."""
    if data is None:
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, "JSON 객체가 아님")
    try:
        out = _Output.model_validate(data)
    except ValidationError as e:
        raise AiServerError(
            ErrorCode.AI_OUTPUT_INVALID, f"형식 오류 {e.error_count()}건"
        ) from e
    indexes = [j.index for j in out.judgements]
    if sorted(indexes) != list(range(len(facts))):
        raise AiServerError(
            ErrorCode.AI_OUTPUT_INVALID, f"판정 번호 {indexes} ≠ 사실 {len(facts)}개"
        )
    verdicts = {j.index: j.verdict for j in out.judgements}
    judgements = [
        FactJudgement(kind=kind, fact=fact, verdict=verdicts[i])
        for i, (kind, fact) in enumerate(facts)
    ]
    return judgements, out.score


class LlmGrader:
    """LLM 으로 채점한다. 재시도할 수 있는 오류는 설정한 횟수까지 다시 부른다 (QUR-001 총 2회·1초)."""

    def __init__(self, chat: JsonChat, attempts: int, wait_seconds: float):
        self._chat = chat
        self._attempts = max(1, attempts)
        self._wait = wait_seconds

    async def grade(self, req: GradeRequest, call: InternalCall) -> GradeResponse:
        facts = facts_of(req)
        prompt = user_prompt(req)
        calls: list[AiCall] = []
        for attempt in range(1, self._attempts + 1):
            try:
                reply: JsonReply = await self._chat.ask(
                    SYSTEM_PROMPT,
                    prompt,
                    purpose=PURPOSE,
                    prompt_version=PROMPT_VERSION,
                    call_ref=f"eval-grading:{req.result_id}:{attempt}",
                    trace_id=call.trace_id,
                )
                calls.append(reply.call)
                judgements, score = read_output(reply.data, facts)
                return GradeResponse(
                    fact_judgements=judgements, score=score, ai_calls=calls
                )
            except AiServerError as e:
                if (
                    calls
                    and calls[-1].result == "success"
                    and e.code is ErrorCode.AI_OUTPUT_INVALID
                ):
                    # JSON 은 읽었지만 내용이 계약과 다름
                    calls[-1] = calls[-1].model_copy(
                        update={"result": "output_invalid"}
                    )
                if not e.code.retryable or attempt == self._attempts:
                    raise
                logger.info(
                    "채점 재시도 %d/%d: %s", attempt, self._attempts, e.code.name
                )
                await asyncio.sleep(self._wait)
        raise AssertionError("unreachable")


class FakeGrader:
    """FAKE_AI=true 일 때 키 없이 쓰는 채점. 사실 글자가 답에 있으면 맞음, 없으면 빠짐.
    점수는 맞은 필수 사실 비율로 1~5점."""

    async def grade(self, req: GradeRequest, call: InternalCall) -> GradeResponse:
        answer = req.answer.casefold()
        judgements = [
            FactJudgement(
                kind=kind,
                fact=fact,
                verdict=Verdict.CORRECT
                if fact.casefold() in answer
                else Verdict.MISSING,
            )
            for kind, fact in facts_of(req)
        ]
        required = [j for j in judgements if j.kind is FactKind.REQUIRED]
        ratio = sum(j.verdict is Verdict.CORRECT for j in required) / len(required)
        return GradeResponse(
            fact_judgements=judgements, score=1 + round(4 * ratio), ai_calls=[]
        )


def get_grader() -> Grader:
    settings: Settings = get_settings()
    if settings.fake_ai:
        return FakeGrader()
    return LlmGrader(
        JsonChat(settings), settings.llm_retry_attempts, settings.llm_retry_wait_seconds
    )
