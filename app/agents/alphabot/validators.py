"""
모델의 최종 답변을 파싱하고, 코드 규칙으로 출처를 검증한다.
"""

from typing import Literal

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


def parse_agent_answer(message: AIMessage) -> AgentAnswer:
    """문자열 또는 Responses API의 텍스트 블록에서 JSON을 읽는다."""

    content = message.content
    if isinstance(content, str):
        text = content
    else:
        text = "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or block.get("type") == "text"
        )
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
