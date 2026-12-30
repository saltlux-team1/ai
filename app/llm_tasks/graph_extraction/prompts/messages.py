"""그래프 추출 모델에 보낼 메시지 조립 (IAPI-002)."""

import json
from functools import cache
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.schemas.graph_extraction import GraphExtractionRequest

PROMPT_VERSION = "graph-extract-v1"


@cache
def _read_prompt() -> str:
    path = Path(__file__).with_name(f"{PROMPT_VERSION}.system.md")

    return path.read_text(encoding="utf-8").removesuffix("\n")


def build_messages(request: GraphExtractionRequest) -> list[BaseMessage]:
    payload = {
        "chunks": [chunk.model_dump(by_alias=True) for chunk in request.chunks],
        "questions": [
            question.model_dump(by_alias=True) for question in request.questions
        ],
    }

    return [
        SystemMessage(content=_read_prompt()),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ]
