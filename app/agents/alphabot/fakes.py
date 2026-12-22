"""
IAPI-012 연동 전 API 경로를 확인하는 가짜 모델·검색.
"""

import json
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from app.agents.alphabot.question_agent import EvidenceCandidate


class NoEvidenceModel:
    """검색을 한 번 요청하고 근거없음을 구조화 출력한다."""

    def bind_tools(self, tools, *, tool_choice, parallel_tool_calls):
        return self

    def invoke(self, messages):
        if isinstance(messages[-1], HumanMessage) and messages[-1].content.startswith("문항:"):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_evidence",
                        "args": {"query_text": messages[-1].content.removeprefix("문항: ")},
                        "id": f"call-{uuid4().hex}",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(
            content=json.dumps(
                {"status": "근거없음", "evidence": [], "answer": "", "usedRefs": []},
                ensure_ascii=False,
            )
        )


def no_evidence_search(query: str) -> list[EvidenceCandidate]:
    return []
