"""채점 서비스 단위 테스트 (LLM 은 가짜로 바꿔 끼운다) (IAPI-009)."""

import asyncio
from datetime import UTC, datetime

import httpx
import openai
import pytest

from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.llm_tasks.eval_grading.fakes import FakeGrader
from app.llm_tasks.eval_grading.llm import JsonReply, to_ai_error
from app.llm_tasks.eval_grading.models import to_grading_facts
from app.llm_tasks.eval_grading.prompts.messages import build_user_prompt
from app.schemas.common import AiCall
from app.schemas.eval_grading import EvalGradingRequest, FactKind, Verdict
from app.services.eval_grading_service import LlmGrader

CALL = InternalCall(run_scope="scope", trace_id="trace-1")


def request(**overrides) -> EvalGradingRequest:
    body = {
        "scope": {"companyId": "1", "handoverId": "2"},
        "runId": "61",
        "resultId": "9001",
        "question": "월말 정산은 누가 하나요?",
        "expectedAnswer": "재무팀 김 대리가 매달 25일에 합니다.",
        "requiredFacts": ["재무팀 김 대리", "매달 25일"],
        "optionalFacts": ["ERP 정산 메뉴"],
        "answer": "재무팀 김 대리가 매달 25일에 합니다.",
    }
    body.update(overrides)
    return EvalGradingRequest.model_validate(body)


def ai_call(ref: str, result: str = "success") -> AiCall:
    return AiCall(
        call_ref=ref,
        purpose="eval_grading",
        model="m",
        prompt_version="v",
        reasoning_setting="none",
        sent_at=datetime.now(UTC),
        input_tokens=10,
        output_tokens=5,
        cache_read_tokens=0,
        cache_write_tokens=0,
        cost_usd=0.0,
        first_token_ms=None,
        total_ms=3,
        result=result,
        stop_reason="stop",
        trace_id="trace-1",
    )


class StubChat:
    """준비한 답(dict·None) 또는 예외를 차례로 돌려준다."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.refs: list[str] = []

    async def ask(self, system, user, *, purpose, prompt_version, call_ref, trace_id):
        self.refs.append(call_ref)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return JsonReply(
            data=reply,
            call=ai_call(
                call_ref, "success" if reply is not None else "output_invalid"
            ),
        )


def grade(chat: StubChat, req: EvalGradingRequest | None = None, attempts: int = 2):
    return asyncio.run(LlmGrader(chat, attempts, 0).grade(req or request(), CALL))


GOOD = {
    "judgements": [
        {"index": 0, "verdict": "correct"},
        {"index": 1, "verdict": "wrong"},
        {"index": 2, "verdict": "missing"},
    ],
    "score": 3,
}


def test_판정을_요청한_사실_순서로_준다():
    res = grade(StubChat(GOOD))

    assert [(j.kind, j.fact, j.verdict) for j in res.fact_judgements] == [
        (FactKind.REQUIRED, "재무팀 김 대리", Verdict.CORRECT),
        (FactKind.REQUIRED, "매달 25일", Verdict.WRONG),
        (FactKind.OPTIONAL, "ERP 정산 메뉴", Verdict.MISSING),
    ]
    assert res.score == 3
    assert [c.call_ref for c in res.ai_calls] == ["eval-grading:9001:1"]
    body = res.model_dump(by_alias=True)
    assert set(body) == {"factJudgements", "score", "aiCalls"}


def test_프롬프트에_필수_다음_부가_순서로_번호를_매긴다():
    req = request()
    prompt = build_user_prompt(req, to_grading_facts(req))
    assert '"index": 0, "kind": "required", "fact": "재무팀 김 대리"' in prompt
    assert '"index": 2, "kind": "optional", "fact": "ERP 정산 메뉴"' in prompt


@pytest.mark.parametrize(
    "bad",
    [
        None,  # JSON 객체가 아님
        {"judgements": GOOD["judgements"][:2], "score": 3},  # 판정 개수 부족
        {
            "judgements": GOOD["judgements"] + [{"index": 3, "verdict": "correct"}],
            "score": 3,
        },
        {
            "judgements": [{**j, "index": 0} for j in GOOD["judgements"]],
            "score": 3,
        },  # 번호 중복
        {**GOOD, "score": 0},
        {**GOOD, "score": 6},
        {**GOOD, "score": 3.5},
        {**GOOD, "score": "3"},
        {**GOOD, "score": True},
        {
            "judgements": [{**GOOD["judgements"][0], "verdict": "partial"}]
            + GOOD["judgements"][1:],
            "score": 3,
        },
        {"judgements": GOOD["judgements"]},  # 점수 없음
    ],
)
def test_출력_형식이_계속_틀리면_재시도_뒤_AI_OUTPUT_INVALID(bad):
    chat = StubChat(bad, bad)
    with pytest.raises(AiServerError) as e:
        grade(chat)
    assert e.value.code is ErrorCode.AI_OUTPUT_INVALID
    assert chat.refs == ["eval-grading:9001:1", "eval-grading:9001:2"]


def test_재시도로_성공하면_두_호출을_모두_남긴다():
    res = grade(StubChat({"judgements": [], "score": 3}, GOOD))
    assert res.score == 3
    assert [(c.call_ref, c.result) for c in res.ai_calls] == [
        ("eval-grading:9001:1", "output_invalid"),
        ("eval-grading:9001:2", "success"),
    ]


def test_일시적_오류면_한_번_더_부른다():
    chat = StubChat(AiServerError(ErrorCode.AI_TIMEOUT), GOOD)
    assert grade(chat).score == 3
    assert len(chat.refs) == 2


def test_설정_오류면_재시도하지_않는다():
    chat = StubChat(AiServerError(ErrorCode.AI_PROVIDER_UNCONFIGURED), GOOD)
    with pytest.raises(AiServerError) as e:
        grade(chat)
    assert e.value.code is ErrorCode.AI_PROVIDER_UNCONFIGURED
    assert len(chat.refs) == 1


_REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _status(cls, code):
    return cls("x", response=httpx.Response(code, request=_REQ), body=None)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (openai.APITimeoutError(request=_REQ), ErrorCode.AI_TIMEOUT),
        (openai.APIConnectionError(request=_REQ), ErrorCode.AI_UNAVAILABLE),
        (_status(openai.RateLimitError, 429), ErrorCode.AI_PROVIDER_LIMIT),
        (_status(openai.AuthenticationError, 401), ErrorCode.AI_PROVIDER_UNCONFIGURED),
        (_status(openai.NotFoundError, 404), ErrorCode.AI_PROVIDER_UNCONFIGURED),
        (_status(openai.InternalServerError, 500), ErrorCode.AI_UNAVAILABLE),
        (_status(openai.BadRequestError, 400), ErrorCode.INTERNAL),
    ],
)
def test_OpenAI_예외를_명세_오류_코드로_바꾼다(error, code):
    assert to_ai_error(error).code is code


def test_가짜_채점은_사실_글자로_판정한다():
    req = request(answer="재무팀 김 대리가 합니다.")
    res = asyncio.run(FakeGrader().grade(req, CALL))
    assert [j.verdict for j in res.fact_judgements] == [
        Verdict.CORRECT,
        Verdict.MISSING,
        Verdict.MISSING,
    ]
    assert res.score == 3  # 필수 1/2 → 1 + round(2)
    assert res.ai_calls == []
