"""알파봇 LLM 인터페이스와 실제 호출 (LangChain).

지시문과 메시지는 prompts/, 도구는 tools.py, 출력 형식은 outputs.py에 있다.
"""

from enum import StrEnum
from typing import Protocol

import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable

from app.agents.alphabot.tools import FindEvidence
from app.core.exceptions import AiServerError, ErrorCode
from app.shared.retry import to_ai_error


class ToolChoice(StrEnum):
    """검색 도구를 부를지 정하는 OpenAI tool_choice 값."""

    REQUIRED = "required"
    AUTO = "auto"
    NONE = "none"


class AlphaModel(Protocol):
    async def answer(
        self, messages: list[BaseMessage], *, tool_choice: ToolChoice
    ) -> AIMessage:
        """문항에 답하거나 근거 검색을 요청한다."""
        ...

    async def select_related(self, messages: list[BaseMessage]) -> AIMessage:
        """반려 사유와 관련된 작성 항목을 고른다."""
        ...

    async def write_question(self, messages: list[BaseMessage]) -> AIMessage:
        """작성자에게 보낼 질문을 만든다."""
        ...


class ChatAlphaModel:
    """LangChain 채팅 모델로 만든 실제 구현."""

    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = llm

    async def answer(
        self, messages: list[BaseMessage], *, tool_choice: ToolChoice
    ) -> AIMessage:
        llm = self._llm.bind_tools(
            [FindEvidence], tool_choice=tool_choice.value, parallel_tool_calls=False
        )

        return await _call_model(llm, messages)

    async def select_related(self, messages: list[BaseMessage]) -> AIMessage:
        return await _call_model(self._llm, messages)

    async def write_question(self, messages: list[BaseMessage]) -> AIMessage:
        return await _call_model(self._llm, messages)


async def _call_model(llm: Runnable, messages: list[BaseMessage]) -> AIMessage:
    """모델을 한 번 부르고 OpenAI 오류를 명세 오류 코드로 바꾼다."""
    # Spring 작업(JOB-06, JOB-07)이 다시 부르므로 여기서는 재시도하지 않는다
    try:
        return await llm.ainvoke(messages)
    except openai.APITimeoutError as e:
        raise AiServerError(ErrorCode.AI_TIMEOUT, detail=type(e).__name__) from e
    except openai.OpenAIError as e:
        raise to_ai_error(e) from e
