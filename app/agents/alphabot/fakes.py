"""
IAPI-012 연동 전 API 경로를 확인하는 가짜 모델·검색.
"""

import json
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from app.agents.alphabot.followup_graph import QUESTION_SYSTEM_PROMPT, SELECT_SYSTEM_PROMPT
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


class FakeFollowupModel:
    """
    보완 질문의 관련 항목 고르기·질문 만들기 가짜 모델.
    관련 항목은 받은 작성 항목을 모두 고르고, 질문은 문항 이름으로 만든다.
    """

    def invoke(self, messages):
        system = messages[0].content
        user = messages[1].content

        if system == SELECT_SYSTEM_PROMPT:
            items = json.loads(user.split("작성 항목:\n", 1)[1])
            output = {"related": [{"workItemId": item["workItemId"], "why": "가짜"} for item in items]}

        elif system == QUESTION_SYSTEM_PROMPT:
            name = user.split("\n", 1)[0].removeprefix("문항: ")
            output = {"question": f"{name}에 대해 알려 주시겠어요?", "missing": name}

        else:
            raise ValueError("알 수 없는 프롬프트입니다")
            
        return AIMessage(content=json.dumps(output, ensure_ascii=False))
