"""FastAPI 의존성. 외부 클라이언트(LLM, 임베딩, Spring) 생성 + 알파봇, 베타봇, 임베딩 서비스 조립

클라이언트는 프로세스에서 한 번만 만든다 (@cache, 연결 재사용)
재시도는 call_with_retry 에서만 하므로 클라이언트 자체 재시도는 끈다 (max_retries=0)
"""

from functools import cache

import httpx
import openai
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.agents.alphabot.context import AlphaDeps
from app.agents.alphabot.evidence_client import HttpEvidenceSearcher
from app.agents.alphabot.fakes import FakeAlphaModel, FakeEvidenceSearcher
from app.agents.alphabot.llm import ChatAlphaModel
from app.agents.alphabot.models import Pricing as AlphaPricing
from app.agents.betabot.context import BetaDeps, BetaSettings
from app.agents.betabot.fakes import FakeBetaModel
from app.agents.betabot.llm import ChatBetaModel, Pricing
from app.core.config import Settings, get_settings
from app.llm_tasks.eval_grading.fakes import FakeGrader
from app.llm_tasks.eval_grading.llm import OpenAiJsonChat
from app.llm_tasks.graph_extraction.llm import get_graph_extraction_model
from app.llm_tasks.latest_grouping.fakes import FakeValueGrouper
from app.llm_tasks.latest_grouping.llm import ChatValueGrouper
from app.llm_tasks.latest_grouping.models import Pricing as GroupingPricing
from app.services.embedding_service import EmbeddingService
from app.services.eval_grading_service import Grader, LlmGrader
from app.services.eval_record_service import (
    FakeRecorder,
    LangSmithRecorder,
    LangSmithStore,
    Recorder,
)
from app.services.graph_extraction_service import GraphExtractionService
from app.services.latest_grouping_service import LatestGroupingService
from app.services.trace_deletion_service import (
    FakeTraceDeleter,
    LangSmithTraceDeleter,
    LangSmithTraceStore,
    TraceDeleter,
)
from app.shared.embedding import (
    FakeEmbedder,
    LangChainEmbedder,
    OpenAiBatchEmbedder,
)
from app.shared.evidence_client import FakeEvidenceClient, HttpEvidenceClient
from app.shared.reranker import FakeReranker, PassthroughReranker

# ====================================
# 클라이언트
# ====================================


# LLM
@cache
def get_chat_model() -> ChatOpenAI:
    settings = get_settings()

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=0,
        max_completion_tokens=settings.beta_max_completion_tokens,
        reasoning_effort=settings.beta_reasoning_effort,
        use_responses_api=False,  # chat completions 에서 도구를 쓰려면 reasoning_effort=none
    )


# 임베딩
@cache
def get_embeddings() -> OpenAIEmbeddings:
    settings = get_settings()

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=0,
        check_embedding_ctx_length=False,  # 질문은 짧아서 토큰 분할 안 함
    )


@cache
def get_backend_http() -> httpx.AsyncClient:
    """Spring 내부 API 클라이언트 (IAPI-012 등)"""
    settings = get_settings()

    return httpx.AsyncClient(
        base_url=settings.backend_base_url, timeout=settings.evidence_timeout_seconds
    )


@cache
def _get_openai_embedder() -> OpenAiBatchEmbedder:
    """프로세스에서 한 번만 만들어 연결을 다시 쓴다."""
    settings = get_settings()
    client = openai.AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        # 전체 시간 제한은 서비스가 맡는다. 재시도는 Spring이 한다
        timeout=settings.embedding_timeout_seconds,
        max_retries=0,
    )

    return OpenAiBatchEmbedder(client, settings.embedding_model)


def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    if settings.fake_ai:
        return EmbeddingService(
            FakeEmbedder(), timeout_seconds=settings.embedding_timeout_seconds
        )

    return EmbeddingService(
        _get_openai_embedder() if settings.openai_api_key else None,
        timeout_seconds=settings.embedding_timeout_seconds,
        usd_per_mtok=settings.openai_embedding_usd_per_mtok,
    )


def get_graph_extraction_service() -> GraphExtractionService:
    return GraphExtractionService(get_settings(), get_graph_extraction_model)


# ====================================
# 최신본 그룹 나누기
# ====================================


@cache
def _get_chat_grouper() -> ChatValueGrouper:
    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        # 값이 많으면 답이 길어 공통 제한(30초)을 쓰지 않는다. 재시도는 Spring이 한다
        timeout=settings.latest_grouping_timeout_seconds,
        max_retries=0,
    )

    return ChatValueGrouper(
        llm,
        model_name=settings.openai_model,
        pricing=GroupingPricing(
            input=settings.openai_price_input,
            cached_input=settings.openai_price_cached_input,
            output=settings.openai_price_output,
        ),
    )


def get_latest_grouping_service() -> LatestGroupingService:
    settings = get_settings()
    timeout_seconds = settings.latest_grouping_timeout_seconds
    if settings.fake_ai:
        return LatestGroupingService(
            FakeValueGrouper(), timeout_seconds=timeout_seconds
        )

    return LatestGroupingService(
        _get_chat_grouper() if settings.openai_api_key else None,
        timeout_seconds=timeout_seconds,
    )


# ====================================
# 알파봇
# ====================================


@cache
def get_alpha_chat_model() -> ChatOpenAI:
    settings = get_settings()

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=0,  # Spring 작업이 다시 부른다. 여기서도 하면 재시도가 곱해진다
    )


def get_alpha_deps() -> AlphaDeps | None:
    """알파봇 의존성. 키가 없으면 None이고 서비스가 503으로 바꾼다.

    IAPI_012_SMOKE를 켜면 가짜 모델로 Spring 검색만 실제로 부른다.
    """
    settings = get_settings()
    if settings.fake_ai and not settings.iapi_012_smoke:
        return AlphaDeps(model=FakeAlphaModel(), evidence=FakeEvidenceSearcher())
    if not settings.fake_ai and settings.openai_api_key is None:
        return None
    if settings.ai_service_token is None:
        return None

    evidence = HttpEvidenceSearcher(
        get_backend_http(), settings.ai_service_token.get_secret_value()
    )
    if settings.fake_ai:
        return AlphaDeps(model=FakeAlphaModel(), evidence=evidence)

    return AlphaDeps(
        model=ChatAlphaModel(get_alpha_chat_model()),
        evidence=evidence,
        model_name=settings.openai_model,
        pricing=AlphaPricing(
            input=settings.openai_price_input,
            cached_input=settings.openai_price_cached_input,
            output=settings.openai_price_output,
        ),
    )


# ====================================
# 베타봇
# ====================================


def _beta_settings(settings: Settings) -> BetaSettings:
    return BetaSettings(
        retrieve_limit=settings.beta_retrieve_limit,
        rerank_top_k=settings.beta_rerank_top_k,
        rerank_min_score=settings.beta_rerank_min_score,
        max_searches=settings.beta_max_searches,
    )


# 실제 클라이언트로 베타봇 조립
@cache
def build_real_beta_deps() -> BetaDeps:
    settings = get_settings()
    retry = {
        "attempts": settings.llm_retry_attempts,
        "wait_seconds": settings.llm_retry_wait_seconds,
    }

    return BetaDeps(
        model=ChatBetaModel(
            get_chat_model(),
            model_name=settings.openai_model,
            pricing=Pricing(
                input=settings.openai_price_input,
                cached_input=settings.openai_price_cached_input,
                output=settings.openai_price_output,
            ),
            **retry,
        ),
        embedder=LangChainEmbedder(get_embeddings(), settings.embedding_model, **retry),
        evidence=HttpEvidenceClient(
            get_backend_http(), settings.ai_service_token.get_secret_value()
        ),
        reranker=PassthroughReranker(),  # TODO 리랭커 제공사가 정해지면 교체
        settings=_beta_settings(settings),
    )


def get_beta_deps() -> BetaDeps | None:
    """베타봇 의존성. 테스트는 app.dependency_overrides 로 바꾼다

    키가 없으면 None -> 서비스에서 503
    여기서 바로 에러를 던지면 본문 검증(422)보다 503이 먼저 나가서 그렇게 함
    """
    settings = get_settings()
    if settings.fake_ai:
        return BetaDeps(
            model=FakeBetaModel(),
            embedder=FakeEmbedder(),
            evidence=FakeEvidenceClient(),
            reranker=FakeReranker(),
            settings=_beta_settings(settings),
        )
    if settings.openai_api_key is None or settings.ai_service_token is None:
        return None

    return build_real_beta_deps()


# ====================================
# 평가
# ====================================


def get_grader() -> Grader:
    settings = get_settings()
    if settings.fake_ai:
        return FakeGrader()

    return LlmGrader(
        OpenAiJsonChat(settings),
        settings.llm_retry_attempts,
        settings.llm_retry_wait_seconds,
    )


@cache
def _get_eval_record_store() -> LangSmithStore:
    """클라이언트와 프로젝트 ID를 다시 쓴다."""
    return LangSmithStore(get_settings())


def get_recorder() -> Recorder:
    settings = get_settings()
    if settings.langsmith_api_key is None and settings.fake_ai:
        return FakeRecorder()

    return LangSmithRecorder(
        _get_eval_record_store(),
        settings.langsmith_eval_project,
        settings.langsmith_timeout_seconds,
        settings.langsmith_poll_seconds,
    )


# ====================================
# 건 종료
# ====================================


@cache
def _get_trace_store() -> LangSmithTraceStore:
    """클라이언트와 프로젝트 ID를 다시 쓴다."""
    return LangSmithTraceStore(get_settings())


def get_trace_deleter() -> TraceDeleter:
    settings = get_settings()
    if settings.langsmith_api_key is None and settings.fake_ai:
        return FakeTraceDeleter()

    return LangSmithTraceDeleter(_get_trace_store(), settings.langsmith_timeout_seconds)
