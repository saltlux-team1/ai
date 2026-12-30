"""모델이 나눈 묶음 검사. 외부 호출이 없는 함수만 둔다."""

from app.core.exceptions import AiServerError, ErrorCode
from app.llm_tasks.latest_grouping.models import ValueGroup


def validate_groups(groups: list[ValueGroup], refs: list[str]) -> None:
    """모든 번호가 한 묶음에 한 번씩 들어 있는지 본다."""
    grouped_refs = [ref for group in groups for ref in group.refs]
    if sorted(grouped_refs) != sorted(refs):
        raise AiServerError(
            ErrorCode.AI_OUTPUT_INVALID, detail="값 번호가 빠지거나 겹치거나 없는 번호"
        )

    if any(not group.refs or not group.label for group in groups):
        raise AiServerError(ErrorCode.AI_OUTPUT_INVALID, detail="빈 묶음이나 빈 이름")
