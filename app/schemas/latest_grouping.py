"""최신본 그룹 나누기 (IAPI-003) 요청과 응답."""

from datetime import date
from typing import Annotated

from pydantic import Field, JsonValue, StringConstraints, field_validator
from pydantic_core import PydanticCustomError

from app.schemas.common import AiCall, CamelModel, RequestModel, Scope

# 요청당 한도는 명세가 구현 담당자에게 맡겼다. 나누면 묶음끼리 다시 대조해야 해서 한 번에 받는다
MAX_VALUES = 500

NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class LatestValue(RequestModel):
    """임시 그래프의 값 하나."""

    value_id: str = Field(min_length=1)
    item: NonBlankText
    value: NonBlankText
    decided_on: date | None  # 날짜를 확인할 수 없으면 null. 필드 자체는 필수다
    metadata: dict[str, JsonValue]  # 거래처처럼 같은 항목인지 가르는 정보


class LatestGroupingRequest(RequestModel):
    scope: Scope
    values: list[LatestValue] = Field(max_length=MAX_VALUES)

    @field_validator("values")
    @classmethod
    def validate_unique_value_ids(cls, values: list[LatestValue]) -> list[LatestValue]:
        if len({value.value_id for value in values}) != len(values):
            raise PydanticCustomError("duplicate_value_id", "valueId가 겹친다")

        return values


class LatestGroup(CamelModel):
    """같은 항목을 가리키는 값 묶음."""

    label: str
    subject: str  # 거래처 같은 대상. 없으면 빈 글자
    value_ids: list[str]


class LatestGroupingResponse(CamelModel):
    groups: list[LatestGroup]
    ai_calls: list[AiCall]
