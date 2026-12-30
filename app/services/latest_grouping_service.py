"""최신본 그룹 나누기 (IAPI-003). 자료에서 뽑은 값을 같은 항목끼리 묶는다.

- 날짜를 비교해 최신 후보를 고르는 일은 부르는 쪽(Spring JOB-04)이 한다.
- 여기서는 재시도하지 않는다. JOB-04가 총 3회(30초, 2분) 다시 부른다.
"""

import asyncio
import logging

from app.core.exceptions import AiServerError, ErrorCode
from app.core.security import InternalCall
from app.llm_tasks.latest_grouping.llm import ValueGrouper
from app.llm_tasks.latest_grouping.models import GroupingResult, LlmUsage, NumberedValue
from app.llm_tasks.latest_grouping.prompts.messages import GROUPING_VERSION
from app.llm_tasks.latest_grouping.validators import validate_groups
from app.schemas.common import AiCall
from app.schemas.latest_grouping import (
    LatestGroup,
    LatestGroupingRequest,
    LatestGroupingResponse,
    LatestValue,
)
from app.shared.ai_calls import Stopwatch, ai_call

logger = logging.getLogger(__name__)

PURPOSE = "latest_group"
CALL_REF = "c1"  # 요청 하나에 모델을 한 번만 부른다
# 추론 강도를 따로 정하지 않고 모델의 기본값을 쓴다
REASONING_SETTING = "default"


class LatestGroupingService:
    def __init__(self, grouper: ValueGrouper | None, *, timeout_seconds: float) -> None:
        self._grouper = grouper  # 키가 없으면 None
        self._timeout_seconds = timeout_seconds

    async def group(
        self, request: LatestGroupingRequest, call: InternalCall
    ) -> LatestGroupingResponse:
        if not request.values:
            return LatestGroupingResponse(groups=[], ai_calls=[])

        # 의존성에서 던지면 본문 검증(422)보다 먼저 나가므로 여기서 확인한다
        if self._grouper is None:
            raise AiServerError(
                ErrorCode.AI_PROVIDER_UNCONFIGURED, detail="OPENAI_API_KEY 없음"
            )

        value_ids, numbered_values = _number_values(request.values)

        watch = Stopwatch()
        result = await self._group_in_time(self._grouper, numbered_values)
        grouping_call = _to_ai_call(result.usage, call, watch)
        validate_groups(result.groups, list(value_ids))

        logger.info(
            "최신본 묶기 companyId=%s handoverId=%s traceId=%s 값=%d 묶음=%d %dms",
            request.scope.company_id,
            request.scope.handover_id,
            call.trace_id,
            len(request.values),
            len(result.groups),
            grouping_call.total_ms,
        )

        return LatestGroupingResponse(
            groups=_to_latest_groups(result, value_ids), ai_calls=[grouping_call]
        )

    async def _group_in_time(
        self, grouper: ValueGrouper, values: list[NumberedValue]
    ) -> GroupingResult:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                return await grouper.group(values)
        except TimeoutError as e:
            raise AiServerError(
                ErrorCode.AI_TIMEOUT,
                detail=f"최신본 묶기 {self._timeout_seconds}초 초과",
            ) from e


def _number_values(
    values: list[LatestValue],
) -> tuple[dict[str, str], list[NumberedValue]]:
    """번호별 실제 ID와 모델에 보낼 값을 만든다.

    실제 ID는 64글자라 모델이 옮겨 적다 틀리기 쉽다. 짧은 번호로 바꿔 보낸다.
    """
    value_ids: dict[str, str] = {}
    numbered_values: list[NumberedValue] = []
    for number, value in enumerate(values, start=1):
        ref = f"V{number}"
        value_ids[ref] = value.value_id
        numbered_values.append(
            NumberedValue(
                ref=ref,
                item=value.item,
                value=value.value,
                decided_on=value.decided_on,
                metadata=value.metadata,
            )
        )

    return value_ids, numbered_values


def _to_latest_groups(
    result: GroupingResult, value_ids: dict[str, str]
) -> list[LatestGroup]:
    return [
        LatestGroup(
            label=group.label,
            subject=group.subject,
            value_ids=[value_ids[ref] for ref in group.refs],
        )
        for group in result.groups
    ]


def _to_ai_call(usage: LlmUsage, call: InternalCall, watch: Stopwatch) -> AiCall:
    return ai_call(
        call_ref=CALL_REF,
        purpose=PURPOSE,
        model=usage.model,
        trace_id=call.trace_id,
        watch=watch,
        prompt_version=GROUPING_VERSION,
        reasoning_setting=REASONING_SETTING,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cost_usd=usage.cost_usd,
        stop_reason=usage.stop_reason,
    )
