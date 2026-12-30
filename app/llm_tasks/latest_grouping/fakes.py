"""값 묶기 가짜 구현. FAKE_AI와 테스트에서 쓴다."""

from app.llm_tasks.latest_grouping.models import (
    GroupingResult,
    LlmUsage,
    NumberedValue,
    ValueGroup,
)


class FakeValueGrouper:
    """항목 이름과 부가 정보가 똑같은 값끼리 묶는다."""

    async def group(self, values: list[NumberedValue]) -> GroupingResult:
        refs_by_name: dict[tuple[str, str], list[str]] = {}
        for value in values:
            subject = ", ".join(
                f"{key}: {text}" for key, text in sorted(value.metadata.items())
            )
            refs_by_name.setdefault((value.item, subject), []).append(value.ref)

        return GroupingResult(
            groups=[
                ValueGroup(label, subject, refs)
                for (label, subject), refs in refs_by_name.items()
            ],
            usage=LlmUsage(model="fake"),
        )
