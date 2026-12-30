"""최신본 그룹 나누기 메시지 조립. 지시문(*.system.md)과 거기에 붙일 값."""

import json
from html import escape
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.llm_tasks.latest_grouping.models import NumberedValue

# 지시문 파일 이름이자 aiCalls의 promptVersion. 지시문을 바꾸면 함께 올린다
GROUPING_VERSION = "latest-group-3"


def _read_prompt(version: str) -> str:
    path = Path(__file__).parent / f"{version}.system.md"

    return path.read_text(encoding="utf-8").rstrip("\n")


GROUPING_PROMPT = _read_prompt(GROUPING_VERSION)


def build_grouping_messages(values: list[NumberedValue]) -> list[BaseMessage]:
    rows = [
        {
            "ref": value.ref,
            "item": value.item,
            "value": value.value,
            "decidedOn": value.decided_on.isoformat() if value.decided_on else None,
            "metadata": value.metadata,
        }
        for value in values
    ]
    # 자료에서 온 글이 태그를 닫고 지시로 읽히지 않게 이스케이프한다
    text = escape(json.dumps(rows, ensure_ascii=False), quote=False)

    return [
        SystemMessage(GROUPING_PROMPT),
        HumanMessage(f"<values>\n{text}\n</values>"),
    ]
