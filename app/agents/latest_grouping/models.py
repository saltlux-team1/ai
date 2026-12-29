"""최신본 그룹 나누기 내부 데이터 타입."""

from dataclasses import dataclass
from datetime import date

from pydantic import JsonValue


@dataclass(frozen=True)
class NumberedValue:
    """모델에 보여 줄 값. 실제 ID 대신 짧은 번호를 쓴다."""

    ref: str  # 예: V1
    item: str
    value: str
    decided_on: date | None
    metadata: dict[str, JsonValue]


@dataclass(frozen=True)
class ValueGroup:
    """같은 항목이라고 모델이 묶은 값."""

    label: str
    subject: str
    refs: list[str]


@dataclass(frozen=True)
class Pricing:
    """1M 토큰당 USD. 모르면 0이고 costUsd도 0이 된다."""

    input: float = 0.0
    cached_input: float = 0.0
    output: float = 0.0


@dataclass(frozen=True)
class LlmUsage:
    """모델 호출 한 번의 사용량."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    stop_reason: str | None = None


@dataclass(frozen=True)
class GroupingResult:
    groups: list[ValueGroup]
    usage: LlmUsage
