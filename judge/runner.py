"""채점 실행. 지표별 입구 세 개가 같은 뼈대(_run)를 쓴다.

- 모델 설정, 출력 스키마, 점수는 공통 코드(app/schemas/eval_judge.py, app/services/eval_scoring.py)를 쓴다.
- 스키마가 같은 묶음마다 첫 답을 먼저 끝내 캐시를 만든 뒤 나머지를 동시에 보낸다.
- 연결 오류, 429, 5xx는 SDK가 다시 시도한다. 출력이 잘못된 답은 다시 부르지 않고 채점 실패로 센다.
"""

import asyncio
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import SecretStr

from app.schemas.eval_judge import (
    JUDGE_EFFORT,
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    JUDGE_THINKING,
    JudgeResult,
    Metric,
    TokenUsage,
    output_schema,
    system_prompt,
)
from app.services.eval_scoring import fact_lines, grade
from judge.data import AnswerRow

logger = logging.getLogger(__name__)

CONCURRENCY = 5
MAX_RETRIES = 5
TIMEOUT_SECONDS = 300

ModelFactory = Callable[[dict[str, Any]], BaseChatModel]  # 출력 스키마 → 모델
OnResult = Callable[[JudgeResult], None]


@dataclass(frozen=True)
class Prompt:
    """실험마다 바꾸는 것 전부. 내용을 고치면 version도 바꾼다."""

    version: str
    instructions: str  # 모든 답에 똑같은 지시. 캐시되려면 512토큰 이상
    item_extra: dict[str, Any] | None = None  # 주장·사실마다 붙는 개인 칸의 스키마
    extra: dict[str, Any] | None = None  # 답 전체에 붙는 개인 칸의 스키마

    def schema(self, metric: Metric, *, is_trap: bool = False) -> dict[str, Any]:
        return output_schema(
            metric, is_trap=is_trap, item_extra=self.item_extra, extra=self.extra
        )


@dataclass(frozen=True)
class PromptSet:
    """한 조의 프롬프트 묶음."""

    faithfulness: Prompt
    faithfulness_trap: Prompt  # 함정 문항용. 스키마가 달라 따로 부른다
    accuracy: Prompt
    completeness: Prompt


def anthropic_models(api_key: SecretStr, **options: Any) -> ModelFactory:
    def make(schema: dict[str, Any]) -> BaseChatModel:
        return ChatAnthropic(
            model=JUDGE_MODEL,
            max_tokens=JUDGE_MAX_TOKENS,
            thinking=JUDGE_THINKING,
            output_config={
                "effort": JUDGE_EFFORT,
                "format": {"type": "json_schema", "schema": schema},
            },
            api_key=api_key,
            max_retries=MAX_RETRIES,
            timeout=TIMEOUT_SECONDS,
            **options,
        )

    return make


async def judge_faithfulness(
    rows: Sequence[AnswerRow],
    prompt: Prompt,
    trap_prompt: Prompt,
    *,
    make_model: ModelFactory,
    on_result: OnResult | None = None,
    concurrency: int = CONCURRENCY,
) -> list[JudgeResult]:
    """답의 주장이 근거 조각에 있는지 채점한다. 일반 문항을 끝낸 뒤 함정 문항을 채점한다."""
    results = []
    for is_trap, group_prompt in ((False, prompt), (True, trap_prompt)):
        results += await _run(
            Metric.FAITHFULNESS,
            [r for r in rows if r.is_trap is is_trap],
            group_prompt,
            make_model,
            on_result,
            concurrency,
            is_trap=is_trap,
        )
    return results


async def judge_accuracy(
    rows: Sequence[AnswerRow],
    prompt: Prompt,
    *,
    make_model: ModelFactory,
    on_result: OnResult | None = None,
    concurrency: int = CONCURRENCY,
) -> list[JudgeResult]:
    """답이 정답 사실과 맞는지 채점한다."""
    return await _run(Metric.ACCURACY, rows, prompt, make_model, on_result, concurrency)


async def judge_completeness(
    rows: Sequence[AnswerRow],
    prompt: Prompt,
    *,
    make_model: ModelFactory,
    on_result: OnResult | None = None,
    concurrency: int = CONCURRENCY,
) -> list[JudgeResult]:
    """필수 사실이 답에 모두 있는지 채점한다."""
    return await _run(
        Metric.COMPLETENESS, rows, prompt, make_model, on_result, concurrency
    )


def user_text(metric: Metric, row: AnswerRow) -> str:
    """답마다 달라지는 내용. 필수·부가 구분은 fact_lines()가 뺀다."""
    if metric is Metric.FAITHFULNESS:
        name, content = "근거_조각", row.evidence
    else:
        name, content = "사실_목록", fact_lines(row.facts)
    return (
        f"<질문>\n{row.question}\n</질문>\n\n"
        f"<{name}>\n{content}\n</{name}>\n\n"
        f"<답>\n{row.answer}\n</답>"
    )


async def _run(
    metric: Metric,
    rows: Sequence[AnswerRow],
    prompt: Prompt,
    make_model: ModelFactory,
    on_result: OnResult | None,
    concurrency: int,
    *,
    is_trap: bool = False,
) -> list[JudgeResult]:
    if not rows:
        return []
    if concurrency < 1:
        raise ValueError("concurrency는 1 이상이어야 함")
    model = make_model(prompt.schema(metric, is_trap=is_trap))
    system = SystemMessage(system_prompt(prompt.instructions))
    limit = asyncio.Semaphore(concurrency)

    async def judge(row: AnswerRow) -> JudgeResult:
        async with limit:
            message = await model.ainvoke(
                [system, HumanMessage(user_text(metric, row))]
            )
        result = grade(
            metric,
            _read_json(message, row.answer_id),
            answer_id=row.answer_id,
            item_id=row.item_id,
            prompt_version=prompt.version,
            facts=row.facts,
            is_trap=is_trap,
            usage=TokenUsage.from_api(message.response_metadata["usage"]),
        )
        if on_result:
            on_result(result)
        return result

    first = await judge(rows[0])  # 캐시를 만든다
    # 하나가 끝내 실패하면 나머지 호출도 멈춘다
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(judge(row)) for row in rows[1:]]
    return [first, *(t.result() for t in tasks)]


def _read_json(message: AIMessage, answer_id: str) -> Any:
    """끝까지 나온 JSON만 읽는다. 아니면 None이고 채점 실패가 된다."""
    stop_reason = message.response_metadata.get("stop_reason")
    if stop_reason != "end_turn":
        logger.warning("출력이 끝나지 않음 %s: stop_reason=%s", answer_id, stop_reason)
        return None
    try:
        return json.loads(message.text)
    except json.JSONDecodeError:
        logger.warning("JSON이 아님 %s", answer_id)
        return None
