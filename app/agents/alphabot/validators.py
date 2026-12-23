"""
모델의 최종 답변을 파싱하고, 코드 규칙으로 출처를 검증한다.
"""

from typing import Literal
import re   # 질문 안에 E1, chunk: 같은 내부 번호가 섞였는지 정규식으로 찾을 때 씀

from langchain_core.messages import AIMessage
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from app.agents.alphabot.state import DraftAnswer, EvidenceRef, Task


class EvidenceLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: str
    label: Literal["답함", "일부", "무관", "옛버전"]


class AgentAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["채움", "근거없음", "충돌"]
    evidence: list[EvidenceLabel]
    answer: str
    usedRefs: list[str]

    @model_validator(mode="after")
    def unique_evidence_refs(self):
        refs = [item.ref for item in self.evidence]
        if len(refs) != len(set(refs)):
            raise ValueError("같은 근거 번호의 라벨이 중복되었습니다")
        return self


def message_text(message: AIMessage) -> str:
    """문자열 또는 Responses API의 텍스트 블록에서 글자만 모은다."""

    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str) or block.get("type") == "text"
    )


def parse_agent_answer(message: AIMessage) -> AgentAnswer:
    """모델의 최종 답변 JSON을 읽는다."""

    text = message_text(message)
    if not text.strip():
        raise ValueError("모델의 최종 답변이 비어 있습니다")
    try:
        return AgentAnswer.model_validate_json(text)
    except ValidationError as exc:
        raise ValueError("모델의 최종 답변 형식이 올바르지 않습니다") from exc


def validate_draft_answer(
    task: Task, refs: dict[str, EvidenceRef], output: AgentAnswer
) -> DraftAnswer:
    """모델 라벨을 참고하되, 채움 여부와 출처 ID는 코드가 결정한다."""

    empty: DraftAnswer = {
        "questionId": task["question_id"],
        "content": None,
        "sourceChunkIds": [],
    }
    if output.status != "채움" or not output.answer.strip():
        return empty

    labels = {item.ref: item.label for item in output.evidence}
    accepted: list[str] = []
    has_direct_answer = False
    for alias in output.usedRefs:
        ref = refs.get(alias)
        label = labels.get(alias)
        if ref is None or ref["kind"] != "chunk" or label not in {"답함", "일부"}:
            continue
        has_direct_answer |= label == "답함"
        if ref["id"] not in accepted:
            accepted.append(ref["id"])

    if not has_direct_answer or not accepted:
        return empty
    return {
        "questionId": task["question_id"],
        "content": output.answer.strip(),
        "sourceChunkIds": accepted,
    }


# ----- 보완질문 -----

QUESTION_MAX_LENGTH = 200
# 모델에 보여준 E번호, 자료 조각 ID 같은 내부 번호가 질문에 섞였는지 본다
_INTERNAL_ID = re.compile(r"(?<![A-Za-z0-9])[EC][0-9]+(?![0-9])|chunk\s*:", re.IGNORECASE)


class RelatedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workItemId: str
    why: str


class RelatedSelection(BaseModel):
    """반려 사유와 관련된 작성 항목 고르기의 모델 출력."""

    model_config = ConfigDict(extra="forbid")

    related: list[RelatedItem]


class GeneratedQuestion(BaseModel):
    """질문 만들기의 모델 출력."""

    model_config = ConfigDict(extra="forbid")

    question: str
    missing: str


def parse_related_selection(message: AIMessage) -> RelatedSelection:
    try:
        return RelatedSelection.model_validate_json(message_text(message))
    except ValidationError as exc:
        raise ValueError("관련 항목 고르기 출력 형식이 올바르지 않습니다") from exc


def filter_related_ids(selection: RelatedSelection, filled_ids: list[str]) -> list[str]:
    """filledItems에 실제로 존재하는 ID만 남기고 중복을 뺀다. 순서는 요청의 filledItems 순서."""

    chosen = {item.workItemId for item in selection.related}
    return [work_item_id for work_item_id in filled_ids if work_item_id in chosen]


def parse_generated_question(message: AIMessage) -> str:
    """LLM이 만든 질문 JSON을 읽고 코드 규칙으로 검사한 질문 문장을 돌려준다."""

    try:
        output = GeneratedQuestion.model_validate_json(message_text(message))
    except ValidationError as exc:
        raise ValueError("질문 출력 형식이 올바르지 않습니다") from exc

    question = output.question.strip()
    if not question:
        raise ValueError("질문이 비어 있습니다")
    if len(question) > QUESTION_MAX_LENGTH:
        raise ValueError("질문이 200자를 넘었습니다")
    if "?" not in question:
        raise ValueError("질문에 물음표가 없습니다")
    if _INTERNAL_ID.search(question):
        raise ValueError("질문에 내부 번호가 들어 있습니다")
    return question


def supported_answer(refs: dict[str, EvidenceRef], output: AgentAnswer) -> str | None:
    """
    질문을 만들 때 '자료에서 확인된 내용'으로 넘길 답.
    저장하지 않고 질문을 좁히는 데만 쓰므로 '일부' 근거도 인정한다.
    실제로 준 자료 조각(E번호)이 답함·일부로 쓰였을 때만 돌려준다.
    """

    if output.status != "채움" or not output.answer.strip():
        return None
    labels = {item.ref: item.label for item in output.evidence}
    for alias in output.usedRefs:
        ref = refs.get(alias)
        if ref is not None and ref["kind"] == "chunk" and labels.get(alias) in {"답함", "일부"}:
            return output.answer.strip()
    return None