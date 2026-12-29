"""AiCall(TBL-030) 기록을 만드는 도우미. 모든 AI 기능이 같은 형식으로 남긴다."""

import time
from datetime import UTC, datetime

from app.schemas.common import AiCall


def now() -> datetime:
    return datetime.now(UTC)


class Stopwatch:
    """호출 한 번의 시작 시각과 걸린 시간(ms)."""

    def __init__(self) -> None:
        self.sent_at = now()
        self._start = time.perf_counter()

    @property
    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)


def ai_call(
    *,
    call_ref: str,
    purpose: str,
    model: str,
    trace_id: str,
    watch: Stopwatch,
    prompt_version: str = "none",
    reasoning_setting: str = "none",
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cost_usd: float = 0.0,
    first_token_ms: int | None = None,
    result: str = "success",
    stop_reason: str | None = None,
) -> AiCall:
    return AiCall(
        call_ref=call_ref,
        purpose=purpose,
        model=model,
        prompt_version=prompt_version,
        reasoning_setting=reasoning_setting,
        sent_at=watch.sent_at,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        cost_usd=cost_usd,
        first_token_ms=first_token_ms,
        total_ms=watch.elapsed_ms,
        result=result,
        stop_reason=stop_reason,
        trace_id=trace_id,
    )
