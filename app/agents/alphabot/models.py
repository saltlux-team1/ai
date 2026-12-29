"""알파봇 내부 데이터 타입."""

from dataclasses import dataclass
from enum import StrEnum

from app.schemas.common import EvidenceKind


class TaskMode(StrEnum):
    """문항 하나를 어떻게 처리할지."""

    FILL = "채움"  # 근거로 답을 쓴다. 근거가 없으면 비워 둔다 (초안)
    FILL_OR_ASK = "채움또는질문"  # 근거가 있으면 채우고 없으면 질문한다 (빈 필수 항목)
    ASK = "질문만"  # 이미 쓴 글은 고치지 않고 질문만 한다 (반려)


@dataclass(frozen=True)
class Task:
    """초안 문항 또는 보완 질문 항목 하나."""

    task_id: str  # 초안은 문항 ID, 보완 질문은 작업본 항목 ID
    question_id: str
    section: str | None
    name: str
    mode: TaskMode
    existing_content: str | None = None  # ASK일 때 이미 쓴 글
    rejection_reason: str | None = None  # ASK일 때 반려 사유


@dataclass(frozen=True)
class EvidenceCandidate:
    """검색 결과 한 조각."""

    kind: EvidenceKind
    id: str
    text: str
    date: str | None


@dataclass(frozen=True)
class ShownEvidence:
    """모델에 E번호로 보여 준 근거의 실제 ID."""

    kind: EvidenceKind
    id: str


@dataclass(frozen=True)
class DraftAnswer:
    """출처 검사를 마친 문항 하나의 답."""

    question_id: str
    content: str | None  # 근거가 없으면 None
    source_chunk_ids: list[str]


@dataclass(frozen=True)
class WrittenItem:
    """반려 때 이미 글이 있는 작업본 항목."""

    work_item_id: str
    question_id: str
    name: str
    content: str


@dataclass(frozen=True)
class Pricing:
    """1M 토큰당 USD. 모르면 0이고 costUsd도 0이 된다."""

    input: float = 0.0
    cached_input: float = 0.0
    output: float = 0.0


class FollowupAction(StrEnum):
    FILL = "fill"
    ASK = "ask"


@dataclass(frozen=True)
class FollowupResult:
    """보완 질문 항목 하나의 결과."""

    work_item_id: str
    action: FollowupAction
    content: str | None = None  # FILL일 때만
    source_chunk_ids: list[str] | None = None  # FILL일 때만
    question: str | None = None  # ASK일 때만
