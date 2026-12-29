"""알파봇 그래프를 실행하는 동안 바뀌지 않는 값."""

from dataclasses import dataclass, field

from app.agents.alphabot.evidence_client import EvidenceSearcher
from app.agents.alphabot.llm import AlphaModel
from app.agents.alphabot.models import Pricing

MAX_CONCURRENT_TASKS = 5  # 한 요청에서 동시에 처리할 문항 수


@dataclass(frozen=True)
class AlphaDeps:
    """외부 클라이언트와 비용 단가. 여러 요청이 함께 쓴다."""

    model: AlphaModel
    evidence: EvidenceSearcher
    model_name: str = "fake-llm"  # 응답에 모델 이름이 없을 때 기록에 쓴다
    pricing: Pricing = field(default_factory=Pricing)


@dataclass(frozen=True)
class AlphaContext:
    """요청마다 만들어 그래프에 넘기는 값."""

    deps: AlphaDeps
    company_id: str
    handover_id: str
    conversation_id: str
    trace_id: str
    purpose: str  # aiCalls의 용도: draft | followup
    # 모델 입력과 로그에 남지 않게 state가 아니라 여기에 둔다
    run_scope: str = field(repr=False)
