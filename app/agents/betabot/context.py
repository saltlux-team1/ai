"""베타봇 그래프를 실행하는 동안 바뀌지 않는 값."""

from dataclasses import dataclass, field

from app.agents.betabot.llm import BetaModel
from app.shared.embedding import Embedder
from app.shared.evidence_client import EvidenceClient
from app.shared.reranker import Reranker


@dataclass(frozen=True)
class BetaSettings:
    """베타봇 설정값 (.env의 BETA_*)."""

    retrieve_limit: int = 20  # IAPI-012에 요청할 후보 수
    rerank_top_k: int = 8  # 답 생성에 넘길 근거 수
    rerank_min_score: float | None = None  # 이 점수 미만은 버림. 없으면 검사 안 함
    max_searches: int = 2  # 한 질문에 find_evidence 최대 횟수 (첫 검색 포함)


@dataclass(frozen=True)
class BetaDeps:
    """외부 클라이언트와 설정. 여러 요청이 함께 쓴다."""

    model: BetaModel
    embedder: Embedder
    evidence: EvidenceClient
    reranker: Reranker
    settings: BetaSettings = BetaSettings()


@dataclass(frozen=True)
class BetaContext:
    """요청마다 만들어 그래프에 넘기는 값."""

    deps: BetaDeps
    # 모델 입력과 로그에 남지 않게 state가 아니라 여기에 둔다
    run_scope: str = field(repr=False)
