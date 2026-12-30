"""구조화된 그래프 추출을 위한 LangChain 연결 (IAPI-002)."""

from functools import cache
from typing import Protocol, cast

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from app.core.config import get_settings
from app.llm_tasks.graph_extraction.outputs import ModelExtraction


class GraphExtractionModel(Protocol):
    async def ainvoke(self, messages: list[BaseMessage]) -> dict[str, object]: ...


@cache
def get_graph_extraction_model() -> GraphExtractionModel:
    settings = get_settings()
    model = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=0,
    ).with_structured_output(
        ModelExtraction, method="json_schema", strict=True, include_raw=True
    )

    return cast(GraphExtractionModel, model)
