"""FastAPI 의존성. 외부 클라이언트(LLM, 임베딩, Spring) 생성 + 베타봇, 임베딩 서비스 조립

클라이언트는 프로세스에서 한 번만 만든다 (@cache, 연결 재사용)
재시도는 call_with_retry 에서만 하므로 클라이언트 자체 재시도는 끈다 (max_retries=0)
"""

from functools import cache

import httpx
import openai
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.agents.betabot.chat_model import ChatBetaModel, Pricing
from app.agents.betabot.graph import BetaDeps, BetaSettings
from app.agents.betabot.model import FakeBetaModel
from app.core.config import Settings, get_settings
from app.services.embedding_service import EmbeddingService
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
    s = get_settings()
    return ChatOpenAI(
        model=s.openai_model,
        api_key=s.openai_api_key,
        timeout=s.openai_timeout_seconds,
        max_retries=0,
        max_completion_tokens=s.beta_max_completion_tokens,
        reasoning_effort=s.beta_reasoning_effort,
        use_responses_api=False,  # chat completions 에서 도구를 쓰려면 reasoning_effort=none
    )


# 임베딩
@cache
def get_embeddings() -> OpenAIEmbeddings:
    s = get_settings()
    return OpenAIEmbeddings(
        model=s.embedding_model,
        api_key=s.openai_api_key,
        timeout=s.openai_timeout_seconds,
        max_retries=0,
        check_embedding_ctx_length=False,  # 질문은 짧아서 토큰 분할 안 함
    )


@cache
def get_backend_http() -> httpx.AsyncClient:
    """Spring 내부 API 클라이언트 (IAPI-012 등)"""
    s = get_settings()
    return httpx.AsyncClient(
        base_url=s.backend_base_url, timeout=s.evidence_timeout_seconds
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


# ====================================
# 베타봇
# ====================================


def _beta_settings(s: Settings) -> BetaSettings:
    return BetaSettings(
        retrieve_limit=s.beta_retrieve_limit,
        rerank_top_k=s.beta_rerank_top_k,
        rerank_min_score=s.beta_rerank_min_score,
        max_searches=s.beta_max_searches,
    )


# 실제 클라이언트로 베타봇 조립
@cache
def build_real_beta_deps() -> BetaDeps:
    s = get_settings()
    retry = {"attempts": s.llm_retry_attempts, "wait_seconds": s.llm_retry_wait_seconds}
    return BetaDeps(
        model=ChatBetaModel(
            get_chat_model(),
            model_name=s.openai_model,
            pricing=Pricing(
                input=s.openai_price_input,
                cached_input=s.openai_price_cached_input,
                output=s.openai_price_output,
            ),
            **retry,
        ),
        embedder=LangChainEmbedder(get_embeddings(), s.embedding_model, **retry),
        evidence=HttpEvidenceClient(
            get_backend_http(), s.ai_service_token.get_secret_value()
        ),
        reranker=PassthroughReranker(),  # TODO 리랭커 제공사가 정해지면 교체
        settings=_beta_settings(s),
    )


def get_beta_deps() -> BetaDeps | None:
    """베타봇 의존성. 테스트는 app.dependency_overrides 로 바꾼다

    키가 없으면 None -> 서비스에서 503
    여기서 바로 에러를 던지면 본문 검증(422)보다 503이 먼저 나가서 그렇게 함
    """
    s = get_settings()
    if s.fake_ai:
        return BetaDeps(
            model=FakeBetaModel(),
            embedder=FakeEmbedder(),
            evidence=FakeEvidenceClient(),
            reranker=FakeReranker(),
            settings=_beta_settings(s),
        )
    if s.openai_api_key is None or s.ai_service_token is None:
        return None
    return build_real_beta_deps()
