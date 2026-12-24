"""베타봇 프롬프트. 지시문(*.system.md) + 메시지 틀 + 틀에 넣을 값"""

import html
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.agents.betabot.model import SearchOutcome, SearchRound
from app.agents.betabot.tools import FIND_EVIDENCE
from app.schemas.beta_answer import HistoryTurn
from app.shared.evidence_client import Candidate

QUERY_VERSION = "query-1"
BETA_VERSION = "beta-2"


# 지시문은 SystemMessage 로 넣는다 (md 안의 중괄호가 템플릿 변수로 읽히지 않게)
def _system(version: str) -> SystemMessage:
    path = Path(__file__).parent / f"{version}.system.md"
    return SystemMessage(path.read_text(encoding="utf-8"))


# ====================================
# 메시지 틀
# ====================================

# 질문 판정 + 첫 검색 문장

QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        _system(QUERY_VERSION),
        ("human", "{history}<question>{question}</question>"),
    ]
)

# 답하기, 다시 찾기
BETA_PROMPT = ChatPromptTemplate.from_messages(
    [
        _system(BETA_VERSION),
        MessagesPlaceholder("history"),  # 앞 대화: 질문·답 메시지 쌍
        ("human", "<question>{question}</question>"),
        MessagesPlaceholder("rounds"),  # 검색: find_evidence 호출·결과 쌍
    ]
)


# ====================================
# 틀에 넣을 값
# ====================================

# 질문, 앞 대화, 근거 본문은 여기서 이스케이프한다 (템플릿은 이스케이프 안 해 줌)


def query_inputs(question: str, history: list[HistoryTurn]) -> dict:
    turns = "".join(
        f"<turn><q>{_esc(t.question)}</q><a>{_esc(t.answer)}</a></turn>"
        for t in history
    )
    return {
        "history": f"<history>{turns}</history>\n" if history else "",
        "question": _esc(question),
    }


# 앞 대화 -> 질문/답 메시지 쌍, 검색 -> 도구 호출/결과 메시지 쌍
def beta_inputs(
    question: str, history: list[HistoryTurn], rounds: list[SearchRound]
) -> dict:
    past: list[BaseMessage] = []
    for t in history:
        past += [
            HumanMessage(f"<question>{_esc(t.question)}</question>"),
            AIMessage(t.answer),
        ]

    searches: list[BaseMessage] = []
    for i, r in enumerate(rounds, start=1):
        call_id = f"search_{i}"
        call = {"name": FIND_EVIDENCE, "args": {"query": r.query}, "id": call_id}
        searches += [
            AIMessage("", tool_calls=[call]),
            ToolMessage(_search_result(r), tool_call_id=call_id),
        ]
    return {"history": past, "question": _esc(question), "rounds": searches}


# 검색 한 번의 결과 -> ToolMessage 내용
def _search_result(r: SearchRound) -> str:
    if r.outcome == SearchOutcome.EMPTY:
        return "result: empty (후보 0건)"
    if r.outcome == SearchOutcome.BELOW_THRESHOLD:
        return "result: below_threshold (후보가 있었지만 관련도 기준 미만)"
    return "result: found\n" + "\n".join(_evidence(c) for c in r.evidence)


# 근거 하나 -> <evidence id=... file=...>본문</evidence>
def _evidence(c: Candidate) -> str:
    attrs = {
        "id": c.ref_key,
        "kind": c.source.kind.value,
        "file": c.source.file_name,
        "location": c.source.location,
        "date": c.source.date.isoformat() if c.source.date else None,
    }
    attr = " ".join(f'{k}="{_esc(str(v))}"' for k, v in attrs.items() if v)
    return f"<evidence {attr}>{_esc(c.text)}</evidence>"


def _esc(s: str) -> str:
    return html.escape(s, quote=True)
