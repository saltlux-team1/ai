"""베타봇 가짜 LLM. FAKE_AI와 테스트에서 쓴다."""

from app.agents.betabot.models import (
    AgentStep,
    AnswerDraft,
    LlmUsage,
    QueryPlan,
    SearchRequest,
    SearchRound,
)
from app.schemas.beta_answer import HistoryTurn, Verdict


class FakeBetaModel:
    """항상 업무 질문으로 본다.

    근거가 있으면 점수가 제일 높은 근거로 답한다.
    없으면 같은 질문으로 다시 찾고, 더 찾을 수 없으면 모름으로 답한다.
    """

    model = "fake-llm"

    async def prepare(self, question: str, history: list[HistoryTurn]) -> QueryPlan:
        return QueryPlan(
            in_scope=True,
            search_query=question,
            usage=LlmUsage(model=self.model, prompt_version="query-fake"),
        )

    async def agent_step(
        self,
        question: str,
        history: list[HistoryTurn],
        rounds: list[SearchRound],
        *,
        can_search: bool,
    ) -> AgentStep:
        usage = LlmUsage(model=self.model, prompt_version="beta-fake")
        candidates = [c for r in rounds for c in r.evidence]

        if candidates:
            top = max(candidates, key=lambda c: c.score)
            draft = AnswerDraft(Verdict.ANSWERED, top.text, [top.ref_key])

            return AgentStep(draft, usage)

        if can_search:
            return AgentStep(SearchRequest(question), usage)

        return AgentStep(AnswerDraft(Verdict.UNKNOWN, None, []), usage)
