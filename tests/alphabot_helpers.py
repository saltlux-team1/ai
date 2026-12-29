"""알파봇 테스트가 함께 쓰는 값과 가짜 모델."""

import asyncio
from typing import Any

from langchain_core.messages import AIMessage

from app.agents.alphabot.context import AlphaContext, AlphaDeps
from app.agents.alphabot.fakes import (
    FakeAlphaModel,
    FakeEvidenceSearcher,
    create_search_message,
    to_json_message,
)
from app.agents.alphabot.models import EvidenceCandidate, Task, TaskMode
from app.schemas.common import EvidenceKind

ANSWER = {
    "status": "채움",
    "evidence": [{"ref": "E1", "label": "답함"}],
    "answer": "월요일 9시",
    "usedRefs": ["E1"],
}


def make_task(task_id: str = "q-1", **changes: Any) -> Task:
    values = {
        "task_id": task_id,
        "question_id": task_id,
        "section": "회의",
        "name": "정기 회의 시간",
        "mode": TaskMode.FILL,
    }

    return Task(**{**values, **changes})


def make_candidate(
    chunk_id: str = "7002", text: str = "월요일 9시", date: str | None = None
) -> EvidenceCandidate:
    return EvidenceCandidate(EvidenceKind.CHUNK, chunk_id, text, date)


def make_context(model=None, evidence=None) -> AlphaContext:
    deps = AlphaDeps(
        model=model or FakeAlphaModel(), evidence=evidence or FakeEvidenceSearcher()
    )

    return AlphaContext(
        deps=deps,
        company_id="11",
        handover_id="501",
        conversation_id="run-test-501-trace-1",
        trace_id="trace-1",
        purpose="draft",
        run_scope="test-scope",
    )


def run_graph(graph, state, context=None, *, max_concurrency: int = 5):
    return asyncio.run(
        graph.ainvoke(
            state,
            config={"max_concurrency": max_concurrency},
            context=context or make_context(),
        )
    )


class ScriptedModel(FakeAlphaModel):
    """정해 둔 횟수만큼 검색을 요청하고 답한다. 받은 tool_choice를 기록한다."""

    def __init__(self, searches: int, bad_answers: int = 0) -> None:
        self.searches = searches
        self.bad_answers = bad_answers
        self.calls = 0
        self.choices: list[str] = []

    async def answer(self, messages, *, tool_choice) -> AIMessage:
        self.calls += 1
        self.choices.append(tool_choice.value)
        if self.calls <= self.searches:
            return create_search_message(f"회의 검색 {self.calls}")
        if self.bad_answers:
            self.bad_answers -= 1
            return AIMessage("이건 JSON이 아님")

        return to_json_message(ANSWER)
