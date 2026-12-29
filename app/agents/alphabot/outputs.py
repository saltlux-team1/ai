"""알파봇 모델 출력 형식. 모델이 쓴 JSON을 읽을 때 쓴다."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AnswerStatus(StrEnum):
    FILLED = "채움"
    NO_EVIDENCE = "근거없음"
    CONFLICT = "충돌"


class EvidenceLabel(StrEnum):
    """근거가 문항에 답하는 정도."""

    ANSWERED = "답함"
    PARTIAL = "일부"
    IRRELEVANT = "무관"
    OUTDATED = "옛버전"


class _ModelOutput(BaseModel):
    # 지시문에 없는 필드가 오면 형식이 틀린 답으로 본다
    model_config = ConfigDict(extra="forbid")


class LabeledEvidence(_ModelOutput):
    ref: str  # 모델에 보여 준 번호. 예: E1
    label: EvidenceLabel


class AnswerOutput(_ModelOutput):
    """문항 하나의 최종 답."""

    status: AnswerStatus
    evidence: list[LabeledEvidence]
    answer: str
    used_refs: list[str] = Field(alias="usedRefs")

    @model_validator(mode="after")
    def validate_unique_refs(self) -> AnswerOutput:
        refs = [item.ref for item in self.evidence]
        if len(refs) != len(set(refs)):
            raise ValueError("같은 근거 번호의 라벨이 중복되었습니다")

        return self


class RelatedItem(_ModelOutput):
    work_item_id: str = Field(alias="workItemId")
    why: str


class SelectionOutput(_ModelOutput):
    """반려 사유와 관련된 작성 항목."""

    related: list[RelatedItem]


class QuestionOutput(_ModelOutput):
    """작성자에게 보낼 질문."""

    question: str
    missing: str
