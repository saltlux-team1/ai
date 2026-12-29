"""최신본 그룹 나누기 모델 출력 형식."""

from pydantic import BaseModel, ConfigDict


class _ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GroupOutput(_ModelOutput):
    label: str
    subject: str
    refs: list[str]


class GroupingOutput(_ModelOutput):
    groups: list[GroupOutput]
