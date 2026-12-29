"""베타봇 그래프: 가짜 클라이언트로 세 판정(답함·모름·업무 밖), 다시 찾기, 출력 검증."""

import asyncio
import dataclasses

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.agents.betabot.context import BetaDeps, BetaSettings
from app.agents.betabot.fakes import FakeBetaModel
from app.agents.betabot.models import (
    AgentStep,
    AnswerDraft,
    ConflictDraft,
    LlmUsage,
    QueryPlan,
    SearchOutcome,
    SearchRequest,
)
from app.api.dependencies import get_beta_deps
from app.core.config import get_settings
from app.main import app
from app.schemas.beta_answer import Verdict
from app.schemas.common import EvidenceKind, EvidenceRef
from app.shared.embedding import FakeEmbedder
from app.shared.evidence_client import (
    Candidate,
    FakeEvidenceClient,
    Source,
    SourceKind,
)
from app.shared.reranker import FakeReranker

URL = "/internal/v1/beta-answers"
TOKEN = "test-backend-token"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "X-Run-Scope": "scope-token",
    "X-Trace-Id": "trace-1",
}
PRICE_QUESTION = "거래처 한빛상사 단가는 얼마예요?"
USAGE = LlmUsage("fake-llm", "beta-fake")


class OutOfScopeModel(FakeBetaModel):
    async def prepare(self, question, history):
        return QueryPlan(False, question, LlmUsage(self.model, "query-fake"))


class ScriptedModel(FakeBetaModel):
    """agent_step이 돌려줄 행동을 차례로 정한다. 받은 입력도 기록한다."""

    def __init__(self, *actions, first_query=None):
        self.actions = list(actions)
        self.first_query = first_query
        self.history_seen = None
        self.can_search_seen: list[bool] = []
        self.rounds_seen = []

    async def prepare(self, question, history):
        self.history_seen = history
        q = self.first_query or question
        return QueryPlan(True, q, LlmUsage(self.model, "query-fake"))

    async def agent_step(self, question, history, rounds, *, can_search):
        self.can_search_seen.append(can_search)
        self.rounds_seen = list(rounds)
        return AgentStep(self.actions.pop(0), USAGE)


def deps(model=None, settings=None) -> BetaDeps:
    return BetaDeps(
        model=model or FakeBetaModel(),
        embedder=FakeEmbedder(),
        evidence=FakeEvidenceClient(),
        reranker=FakeReranker(),
        settings=settings or BetaSettings(),
    )


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(get_settings(), "backend_service_token", SecretStr(TOKEN))

    def _ask(question=PRICE_QUESTION, history=None, use=None):
        app.dependency_overrides[get_beta_deps] = lambda: use or deps()
        try:
            with TestClient(app) as c:
                r = c.post(
                    URL,
                    headers=HEADERS,
                    json={
                        "scope": {"companyId": "11", "handoverId": "501"},
                        "question": question,
                        "history": history or [],
                    },
                )
        finally:
            app.dependency_overrides.clear()
        assert r.status_code == 200, r.text
        return r.json()

    return _ask


def purposes(res):
    return [c["purpose"] for c in res["aiCalls"]]


# ====================================
# 세 판정
# ====================================


def test_근거가_있으면_첫_검색으로_답함(ask):
    res = ask()
    assert res["verdict"] == "answered"
    assert res["answer"]
    assert res["evidence"] == [{"kind": "chunk", "id": "7002"}]
    assert res["conversationId"] == "run-beta-501-trace-1"
    assert purposes(res) == ["beta_query", "embedding", "rerank", "beta_answer"]
    assert [c["callRef"] for c in res["aiCalls"]] == ["c1", "c2", "c3", "c4"]
    assert all(c["traceId"] == "trace-1" for c in res["aiCalls"])
    assert len(res["toolCalls"]) == 1
    tool = res["toolCalls"][0]
    assert tool["toolName"] == "find_evidence"
    assert tool["callRef"] == "c1"  # prepare_query가 만든 검색 문장
    assert tool["targetId"] == "chunk:7002"
    assert tool["arguments"] == {"limit": 20}


def test_두_번_찾아도_없으면_모름(ask):
    res = ask(question="휴가 규정 알려줘")
    assert res["verdict"] == "unknown"
    assert res["answer"] is None
    assert res["evidence"] == []
    # 후보 0건이면 리랭커는 부르지 않음
    assert purposes(res) == [
        "beta_query",
        "embedding",
        "beta_answer",
        "embedding",
        "beta_answer",
    ]
    assert len(res["toolCalls"]) == 2
    assert res["toolCalls"][1]["callRef"] == "c3"  # 다시 찾기를 요청한 agent 호출


def test_업무_밖이면_검색하지_않음(ask):
    res = ask(use=deps(model=OutOfScopeModel()))
    assert res["verdict"] == "out_of_scope"
    assert res["answer"] is None
    assert purposes(res) == ["beta_query"]
    assert res["toolCalls"] == []


# ====================================
# 다시 찾기
# ====================================


def test_첫_검색이_0건이면_검색_문장을_바꿔_다시_찾아_답함(ask):
    model = ScriptedModel(
        SearchRequest("거래처 한빛상사 단가는"),
        AnswerDraft(Verdict.ANSWERED, "1,200원이에요", ["chunk:7002"]),
        first_query="휴가 규정",
    )
    res = ask(use=deps(model=model))
    assert res["verdict"] == "answered"
    assert res["evidence"] == [{"kind": "chunk", "id": "7002"}]
    assert len(res["toolCalls"]) == 2
    assert res["toolCalls"][0]["targetId"] is None
    assert res["toolCalls"][1]["targetId"] == "chunk:7002"
    assert [r.outcome for r in model.rounds_seen] == [
        SearchOutcome.EMPTY,
        SearchOutcome.FOUND,
    ]


def test_기준_점수_미만이면_다시_찾고_그래도_미만이면_모름(ask):
    model = ScriptedModel(
        SearchRequest("한빛상사 단가"),
        AnswerDraft(Verdict.UNKNOWN, None, []),
    )
    res = ask(use=deps(model=model, settings=BetaSettings(rerank_min_score=2.0)))
    assert res["verdict"] == "unknown"
    assert [r.outcome for r in model.rounds_seen] == [
        SearchOutcome.BELOW_THRESHOLD,
        SearchOutcome.BELOW_THRESHOLD,
    ]
    assert purposes(res).count("rerank") == 2


def test_검색은_최대_횟수까지만_그_뒤엔_도구_없이_답함(ask):
    model = ScriptedModel(
        SearchRequest("다른 말"),
        SearchRequest("또 다른 말"),  # can_search=False인데 도구를 부름 → 모름
    )
    res = ask(question="휴가 규정 알려줘", use=deps(model=model))
    assert res["verdict"] == "unknown"
    assert len(res["toolCalls"]) == 2
    assert model.can_search_seen == [True, False]


def test_검색_횟수는_설정으로_바꿀_수_있음(ask):
    model = ScriptedModel(AnswerDraft(Verdict.UNKNOWN, None, []))
    res = ask(
        question="휴가 규정 알려줘",
        use=deps(model=model, settings=BetaSettings(max_searches=1)),
    )
    assert res["verdict"] == "unknown"
    assert len(res["toolCalls"]) == 1
    assert model.can_search_seen == [False]


# ====================================
# 출력 검증
# ====================================


def test_이번_실행에_없는_근거만_고르면_모름(ask):
    model = ScriptedModel(
        AnswerDraft(Verdict.ANSWERED, "1,200원이에요", ["chunk:9999"])
    )
    res = ask(use=deps(model=model))
    assert res["verdict"] == "unknown"
    assert res["evidence"] == []


def test_빈_답이면_모름(ask):
    model = ScriptedModel(AnswerDraft(Verdict.ANSWERED, "  ", ["chunk:7002"]))
    res = ask(use=deps(model=model))
    assert res["verdict"] == "unknown"


def test_다른_값은_확인된_근거만_남김(ask):
    model = ScriptedModel(
        AnswerDraft(
            Verdict.ANSWERED,
            "한빛상사 단가는 1,200원이에요. 이전 값 1,100원도 자료에 있어요.",
            ["chunk:7002", "chunk:9999"],
            conflicts=[
                ConflictDraft("1,100원", ["chunk:7001"]),
                ConflictDraft("900원", ["chunk:9999"]),
            ],
        )
    )
    res = ask(use=deps(model=model))
    assert res["verdict"] == "answered"
    assert res["evidence"] == [{"kind": "chunk", "id": "7002"}]
    assert res["conflicts"] == [
        {"value": "1,100원", "evidence": [{"kind": "chunk", "id": "7001"}]}
    ]


def test_앞_대화는_최근_것만_넣음(ask):
    model = ScriptedModel(AnswerDraft(Verdict.UNKNOWN, None, []))
    history = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(10)]
    ask(history=history, use=deps(model=model))
    max_turns = get_settings().beta_history_max_turns
    assert [t.question for t in model.history_seen] == [
        f"q{i}" for i in range(10 - max_turns, 10)
    ]


# ====================================
# 검색 근거 목록 (평가용)
# ====================================


class ScriptedEvidenceClient(FakeEvidenceClient):
    """검색할 때마다 정해 둔 후보를 차례로 돌려준다."""

    def __init__(self, *results: list[Candidate]) -> None:
        self.results = list(results)

    async def search(self, query, *, run_scope, trace_id):
        return self.results.pop(0)


def chunk(chunk_id: str, score: float) -> Candidate:
    return Candidate(
        evidence=EvidenceRef(kind=EvidenceKind.CHUNK, id=chunk_id),
        text="단가는 1,200원이다.",
        source=Source(kind=SourceKind.MATERIAL),
        score=score,
        doc_id="15",
        start_char=800,
        end_char=1600,
    )


def approved_item(item_id: str, score: float) -> Candidate:
    return Candidate(
        evidence=EvidenceRef(kind=EvidenceKind.APPROVED_ITEM, id=item_id),
        text="단가: 1,200원",
        source=Source(kind=SourceKind.APPROVED),
        score=score,
    )


def retrieved_ids(res):
    return [e["id"] for e in res["retrievedEvidence"]]


def test_검색_근거는_답에_쓰지_않은_것도_순위순으로_위치와_함께_줌(ask):
    evidence = ScriptedEvidenceClient(
        [approved_item("31", 0.9), chunk("7002", 0.8), chunk("7001", 0.7)]
    )
    model = ScriptedModel(AnswerDraft(Verdict.ANSWERED, "1,200원", ["chunk:7002"]))

    res = ask(use=dataclasses.replace(deps(model=model), evidence=evidence))

    location = {"docId": "15", "startChar": 800, "endChar": 1600}
    no_location = {"docId": None, "startChar": None, "endChar": None}
    assert res["evidence"] == [{"kind": "chunk", "id": "7002"}]
    assert res["retrievedEvidence"] == [
        {"kind": "approved_item", "id": "31", **no_location},
        {"kind": "chunk", "id": "7002", **location},
        {"kind": "chunk", "id": "7001", **location},
    ]


def test_두_번_검색하면_차례로_잇고_중복은_먼저_나온_것만_남김(ask):
    evidence = ScriptedEvidenceClient(
        [chunk("1", 0.5), chunk("2", 0.4)],
        [chunk("3", 0.9), chunk("1", 0.8)],
    )
    model = ScriptedModel(
        SearchRequest("다른 말"),
        AnswerDraft(Verdict.ANSWERED, "1,200원", ["chunk:3"]),
    )

    res = ask(use=dataclasses.replace(deps(model=model), evidence=evidence))

    assert retrieved_ids(res) == ["1", "2", "3"]


def test_모름이어도_검색_근거는_비우지_않음(ask):
    evidence = ScriptedEvidenceClient([chunk("7002", 0.8)])
    model = ScriptedModel(AnswerDraft(Verdict.UNKNOWN, None, []))

    res = ask(use=dataclasses.replace(deps(model=model), evidence=evidence))

    assert res["verdict"] == "unknown"
    assert res["evidence"] == []
    assert retrieved_ids(res) == ["7002"]


def test_업무_밖이면_검색_근거가_빈_목록(ask):
    res = ask(use=deps(model=OutOfScopeModel()))

    assert res["retrievedEvidence"] == []


# ====================================
# 시간 제한
# ====================================


class HangingEvidenceClient(FakeEvidenceClient):
    """응답이 끝내 오지 않는 Spring."""

    async def search(self, query, *, run_scope, trace_id):
        await asyncio.Event().wait()


def test_전체_시간을_넘기면_504_AI_TIMEOUT(monkeypatch):
    monkeypatch.setattr(get_settings(), "backend_service_token", SecretStr(TOKEN))
    monkeypatch.setattr(get_settings(), "beta_timeout_seconds", 0.01)
    hanging = dataclasses.replace(deps(), evidence=HangingEvidenceClient())
    app.dependency_overrides[get_beta_deps] = lambda: hanging

    try:
        with TestClient(app) as client:
            response = client.post(
                URL,
                headers=HEADERS,
                json={
                    "scope": {"companyId": "11", "handoverId": "501"},
                    "question": PRICE_QUESTION,
                    "history": [],
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 504
    assert response.json()["businessCode"] == "AI_TIMEOUT"
