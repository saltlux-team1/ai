"""베타봇 메시지 조립. 지시문(*.system.md), 메시지 틀, 틀에 넣을 값.

템플릿이 이스케이프를 해 주지 않아 질문, 앞 대화, 근거 본문은 여기서 이스케이프한다.
"""

import html
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.agents.betabot.models import SearchOutcome, SearchRound
from app.agents.betabot.tools import FIND_EVIDENCE
from app.schemas.beta_answer import HistoryTurn
from app.shared.evidence_client import Candidate

# 지시문 파일 이름이자 aiCalls의 promptVersion. 지시문을 바꾸면 함께 올린다
QUERY_VERSION = "query-1"
BETA_VERSION = "beta-2"


def _create_system_message(version: str) -> SystemMessage:
    # 문자열로 넣으면 md 안의 중괄호가 템플릿 변수로 읽혀서 SystemMessage로 넣는다
    path = Path(__file__).parent / f"{version}.system.md"

    return SystemMessage(path.read_text(encoding="utf-8"))


# ====================================
# 메시지 틀
# ====================================

# 질문 판정과 첫 검색 문장
QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        _create_system_message(QUERY_VERSION),
        ("human", "{history}<question>{question}</question>"),
    ]
)

# 답하기, 다시 찾기
BETA_PROMPT = ChatPromptTemplate.from_messages(
    [
        _create_system_message(BETA_VERSION),
        MessagesPlaceholder("history"),  # 앞 대화: 질문과 답 메시지 쌍
        ("human", "<question>{question}</question>"),
        MessagesPlaceholder("rounds"),  # 검색: find_evidence 호출과 결과 쌍
    ]
)


# ====================================
# 틀에 넣을 값
# ====================================


def build_query_inputs(question: str, history: list[HistoryTurn]) -> dict[str, Any]:
    """QUERY_PROMPT에 넣을 값. 앞 대화는 글 하나로 합친다."""
    turns = "".join(
        f"<turn><q>{_escape(t.question)}</q><a>{_escape(t.answer)}</a></turn>"
        for t in history
    )

    return {
        "history": f"<history>{turns}</history>\n" if history else "",
        "question": _escape(question),
    }


def build_beta_inputs(
    question: str, history: list[HistoryTurn], rounds: list[SearchRound]
) -> dict[str, Any]:
    """BETA_PROMPT에 넣을 값. 앞 대화와 검색은 메시지 목록으로 넣는다."""
    return {
        "history": _to_history_messages(history),
        "question": _escape(question),
        "rounds": _to_search_messages(rounds),
    }


def _to_history_messages(history: list[HistoryTurn]) -> list[BaseMessage]:
    """앞 대화를 질문과 답 메시지 쌍으로 바꾼다."""
    messages: list[BaseMessage] = []
    for turn in history:
        messages += [
            HumanMessage(f"<question>{_escape(turn.question)}</question>"),
            AIMessage(turn.answer),
        ]

    return messages


def _to_search_messages(rounds: list[SearchRound]) -> list[BaseMessage]:
    """검색마다 도구 호출과 결과 메시지 쌍으로 바꾼다.

    첫 검색은 코드가 했지만, 모델에는 도구를 부른 것과 같은 모양으로 보여 준다.
    """
    messages: list[BaseMessage] = []
    for number, search_round in enumerate(rounds, start=1):
        call_id = f"search_{number}"
        call = {
            "name": FIND_EVIDENCE,
            "args": {"query": search_round.query},
            "id": call_id,
        }
        messages += [
            AIMessage("", tool_calls=[call]),
            ToolMessage(_to_search_result(search_round), tool_call_id=call_id),
        ]

    return messages


def _to_search_result(search_round: SearchRound) -> str:
    """모델이 읽을 검색 결과. empty, below_threshold는 지시문에서도 쓰는 말이다."""
    if search_round.outcome == SearchOutcome.EMPTY:
        return "result: empty (후보 0건)"
    if search_round.outcome == SearchOutcome.BELOW_THRESHOLD:
        return "result: below_threshold (후보가 있었지만 관련도 기준 미만)"

    return "result: found\n" + "\n".join(
        _to_evidence_tag(c) for c in search_round.evidence
    )


def _to_evidence_tag(candidate: Candidate) -> str:
    """<evidence id=... file=...>본문</evidence>. 값이 없는 속성은 뺀다."""
    source = candidate.source
    attributes = {
        "id": candidate.ref_key,
        "kind": source.kind.value,
        "file": source.file_name,
        "location": source.location,
        "date": source.date.isoformat() if source.date else None,
    }
    attribute_text = " ".join(
        f'{name}="{_escape(str(value))}"' for name, value in attributes.items() if value
    )

    return f"<evidence {attribute_text}>{_escape(candidate.text)}</evidence>"


def _escape(text: str) -> str:
    """본문에 든 태그가 지시문의 태그로 읽히지 않게 한다."""
    return html.escape(text, quote=True)
