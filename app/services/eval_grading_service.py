"""평가 채점 (IAPI-009). 베타봇 답을 골든셋 사실과 견줘 판정과 1~5점을 매긴다 (DEC-033).

서비스 데이터는 바꾸지 않는다. 같은 요청을 다시 보내면 모델을 다시 부르고, 저장은 Spring이 한 번만 한다.
"""

import asyncio
import logging
from typing import Protocol

from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.llm_tasks.eval_grading.llm import (
    RESULT_OUTPUT_INVALID,
    RESULT_SUCCESS,
    JsonChat,
    JsonReply,
)
from app.llm_tasks.eval_grading.models import to_grading_facts
from app.llm_tasks.eval_grading.outputs import (
    to_fact_judgements,
    validate_grading_output,
)
from app.llm_tasks.eval_grading.prompts.messages import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from app.schemas.common import AiCall
from app.schemas.eval_grading import EvalGradingRequest, EvalGradingResponse

logger = logging.getLogger(__name__)

PURPOSE = "eval_grading"


class Grader(Protocol):
    async def grade(
        self, request: EvalGradingRequest, call: InternalCall
    ) -> EvalGradingResponse: ...


class LlmGrader:
    """LLM으로 채점한다. 일시적 오류와 형식 오류는 정한 횟수까지 다시 부른다 (QUR-001 총 2회, 1초).

    형식이 틀린 호출도 비용이 들어 기록에 남겨야 하므로 shared/retry.py를 쓰지 않는다.
    """

    def __init__(self, chat: JsonChat, attempts: int, wait_seconds: float) -> None:
        self._chat = chat
        self._attempts = max(1, attempts)
        self._wait_seconds = wait_seconds

    async def grade(
        self, request: EvalGradingRequest, call: InternalCall
    ) -> EvalGradingResponse:
        facts = to_grading_facts(request)
        user_prompt = build_user_prompt(request, facts)
        ai_calls: list[AiCall] = []

        for attempt in range(1, self._attempts + 1):
            try:
                reply = await self._ask(user_prompt, request, call, attempt)
                ai_calls.append(reply.call)
                output = validate_grading_output(reply.data, facts)
            except AiServerError as e:
                if e.code is ErrorCode.AI_OUTPUT_INVALID:
                    _mark_output_invalid(ai_calls)
                if not e.code.retryable or attempt == self._attempts:
                    raise

                logger.info(
                    "채점 재시도 %d/%d: %s", attempt, self._attempts, e.code.name
                )
                await asyncio.sleep(self._wait_seconds)
                continue

            return EvalGradingResponse(
                fact_judgements=to_fact_judgements(output, facts),
                score=output.score,
                ai_calls=ai_calls,
            )

        raise AssertionError("unreachable")

    async def _ask(
        self,
        user_prompt: str,
        request: EvalGradingRequest,
        call: InternalCall,
        attempt: int,
    ) -> JsonReply:
        return await self._chat.ask(
            SYSTEM_PROMPT,
            user_prompt,
            purpose=PURPOSE,
            prompt_version=PROMPT_VERSION,
            call_ref=f"eval-grading:{request.result_id}:{attempt}",
            trace_id=call.trace_id,
        )


def _mark_output_invalid(ai_calls: list[AiCall]) -> None:
    """JSON은 읽었지만 내용이 약속과 다르면 성공으로 남은 마지막 기록을 고친다."""
    if ai_calls and ai_calls[-1].result == RESULT_SUCCESS:
        ai_calls[-1] = ai_calls[-1].model_copy(update={"result": RESULT_OUTPUT_INVALID})
