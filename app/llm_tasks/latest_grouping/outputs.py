"""최신본 그룹 나누기 모델 출력 형식."""

from typing import Any

from pydantic import BaseModel, ConfigDict, create_model

from app.core.exceptions import AiServerError, ErrorCode
from app.llm_tasks.latest_grouping.models import ValueGroup


class _ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GroupOutput(_ModelOutput):
    id: str  # 예: G1
    label: str
    subject: str


class GroupingOutput(_ModelOutput):
    """묶음을 먼저 정하고, 값마다 어느 묶음인지 적는다."""

    groups: list[GroupOutput]
    assignments: BaseModel  # 실제 필드는 create_output_type이 요청마다 만든다


def create_output_type(refs: list[str]) -> type[GroupingOutput]:
    """값 번호를 모두 필수 필드로 둔 출력 형식을 만든다.

    묶음마다 번호를 적게 하면 값이 많을 때 빠뜨리거나 두 번 적을 수 있다.
    번호를 필수 필드로 두면 모델이 하나씩 모두 채워야 답이 끝난다.
    """
    fields: dict[str, Any] = {ref: (str, ...) for ref in refs}
    assignments_type = create_model(
        "AssignmentsOutput", __base__=_ModelOutput, **fields
    )

    return create_model(
        "GroupingOutput", __base__=GroupingOutput, assignments=(assignments_type, ...)
    )


def to_value_groups(output: GroupingOutput) -> list[ValueGroup]:
    """값마다 적힌 묶음 번호로 묶음을 만든다. 값이 없는 묶음은 뺀다.

    이름과 대상이 같은 묶음은 합친다. 값이 많으면 모델이 같은 항목을 두 번 만들기도 하고,
    latest_items는 건마다 항목 이름과 대상이 같은 행을 하나만 저장할 수 있다.
    """
    refs_by_group: dict[str, list[str]] = {group.id: [] for group in output.groups}
    if len(refs_by_group) != len(output.groups):
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="묶음 번호 겹침")

    for ref, group_id in output.assignments.model_dump().items():
        if group_id not in refs_by_group:
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="없는 묶음 번호")
        refs_by_group[group_id].append(ref)

    refs_by_name: dict[tuple[str, str], list[str]] = {}
    for group in output.groups:
        if refs := refs_by_group[group.id]:
            name = (group.label.strip(), group.subject.strip())
            refs_by_name.setdefault(name, []).extend(refs)

    return [
        ValueGroup(label, subject, refs)
        for (label, subject), refs in refs_by_name.items()
    ]
