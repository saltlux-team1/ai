"""알파봇 가짜 구현. FAKE_AI와 테스트에서 쓴다."""

import json
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.agents.alphabot.llm import ToolChoice
from app.agents.alphabot.models import EvidenceCandidate
from app.agents.alphabot.tools import FIND_EVIDENCE
from app.shared.evidence_client import EvidenceQuery


class FakeAlphaModel:
    """검색을 한 번 하고 근거가 없다고 답한다.

    관련 항목은 받은 것을 모두 고르고, 질문은 문항 이름으로 만든다.
    """

    async def answer(
        self, messages: list[BaseMessage], *, tool_choice: ToolChoice
    ) -> AIMessage:
        if isinstance(messages[-1], ToolMessage):
            return to_json_message(
                {"status": "근거없음", "evidence": [], "answer": "", "usedRefs": []}
            )

        return create_search_message(messages[-1].content.removeprefix("문항: "))

    async def select_related(self, messages: list[BaseMessage]) -> AIMessage:
        items = json.loads(messages[-1].content.split("작성 항목:\n", 1)[1])

        return to_json_message(
            {
                "related": [
                    {"workItemId": item["workItemId"], "why": "가짜"} for item in items
                ]
            }
        )

    async def write_question(self, messages: list[BaseMessage]) -> AIMessage:
        name = messages[-1].content.split("\n", 1)[0].removeprefix("문항: ")

        return to_json_message(
            {"question": f"{name}에 대해 알려 주시겠어요?", "missing": name}
        )


class FakeEvidenceSearcher:
    """정해 둔 근거를 돌려주고 받은 검색 문장을 모은다. 기본은 근거 없음."""

    def __init__(self, candidates: list[EvidenceCandidate] | None = None) -> None:
        self.candidates = candidates or []
        self.query_texts: list[str] = []

    async def search(
        self, query: EvidenceQuery, *, run_scope: str, trace_id: str
    ) -> list[EvidenceCandidate]:
        self.query_texts.append(query.query_text)

        return self.candidates


def create_search_message(query_text: str) -> AIMessage:
    """모델이 검색을 요청한 메시지."""
    call = {
        "name": FIND_EVIDENCE,
        "args": {"query_text": query_text},
        "id": f"call-{uuid4().hex}",
    }

    return AIMessage("", tool_calls=[call])


def to_json_message(output: dict[str, Any]) -> AIMessage:
    """모델이 JSON으로 답한 메시지."""
    return AIMessage(json.dumps(output, ensure_ascii=False))
