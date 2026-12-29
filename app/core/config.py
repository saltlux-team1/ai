"""공통 설정. .env 값을 읽는다. 새 설정은 여기와 .env.example에 같이 추가한다."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # 공통
    app_env: str = "local"  # local | dev | prod
    log_level: str = "INFO"
    fake_ai: bool = False
    iapi_012_smoke: bool = False  # 가짜 모델로 Spring 검색 호출 확인 (FAKE_AI=true)

    # 서버 간 인증
    backend_service_token: SecretStr | None = None  # Spring → AI 서버
    ai_service_token: SecretStr | None = None  # AI 서버 → Spring (IAPI-012)
    run_scope_secret: SecretStr | None = None
    graph_extraction_scope_secret: SecretStr | None = None
    backend_base_url: str = "http://localhost:8080"

    # LLM (OpenAI)
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-large"
    embedding_timeout_seconds: float = 55.0  # IAPI-001 전체 제한 (Spring 60초보다 짧게)
    openai_embedding_usd_per_mtok: float = 0.13  # 비용 계산용 (USD / 100만 토큰)
    openai_timeout_seconds: float = 30.0
    llm_retry_attempts: int = 2
    llm_retry_wait_seconds: float = 1.0
    # 호출 비용 계산용 단가 (USD / 100만 토큰). 모델을 바꾸면 같이 고친다
    openai_input_usd_per_mtok: float = 0.0
    openai_output_usd_per_mtok: float = 0.0

    # 채점기 실험 (judge/). 모델과 설정은 app/schemas/eval_judge.py에 고정돼 있다
    anthropic_api_key: SecretStr | None = None

    # 베타봇 (IAPI-007)
    beta_question_max_chars: int = 1000  # 질문 길이 상한 (구현 담당자가 정함, C-37)
    beta_history_max_turns: int = 6  # 모델에 넣을 앞 대화 수 (최근 것부터)
    beta_retrieve_limit: int = 20  # IAPI-012에 요청할 후보 수
    beta_rerank_top_k: int = 8  # 답 생성에 넘길 근거 수
    beta_rerank_min_score: float | None = None  # 이 점수 미만 근거는 버림
    beta_max_searches: int = 2  # 근거 찾기 최대 횟수 (첫 검색 포함, 다시 찾기 1번)
    beta_timeout_seconds: float = 9.0  # 요청 전체 시간 제한 (IAPI-007 검토값)
    # chat completions에서 도구를 쓰려면 gpt-6-luna는 none이어야 함 (추론을 켜려면 Responses API로)
    beta_reasoning_effort: str | None = "none"
    beta_max_completion_tokens: int = 4096
    evidence_timeout_seconds: float = 2.0  # IAPI-012 시간 제한 (검토값)

    # 알파봇 (IAPI-004, IAPI-005)
    alpha_timeout_seconds: float = 55.0  # 요청 전체 제한 (Spring 60초보다 짧게)

    # 최신본 그룹 나누기 (IAPI-003)
    latest_grouping_timeout_seconds: float = 115.0  # 전체 제한 (Spring 120초보다 짧게)

    # OpenAI 가격 (1M 토큰당 USD, costUsd 계산용. 모르면 0)
    openai_price_input: float = 0.0
    openai_price_cached_input: float = 0.0
    openai_price_output: float = 0.0

    # 리랭커 (제공사 미정)
    reranker_api_key: SecretStr | None = None

    # LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "nagalge-ai"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    # IAPI-010 평가 기록
    langsmith_eval_project: str = "nagalge-eval"
    # LangSmith 작업 한 번 전체 시간 제한. Spring 읽기 제한(60초)보다 짧게
    langsmith_timeout_seconds: float = 30.0
    langsmith_poll_seconds: float = 1.0  # 보낸 기록이 조회되는지 확인하는 간격

    @field_validator(
        "backend_service_token",
        "ai_service_token",
        "run_scope_secret",
        "graph_extraction_scope_secret",
        "openai_api_key",
        "anthropic_api_key",
        "reranker_api_key",
        "langsmith_api_key",
        "beta_rerank_min_score",
        "beta_reasoning_effort",
        mode="before",
    )
    @classmethod
    def empty_is_none(cls, v):
        # .env에 `KEY=`처럼 비워 둔 값은 없음으로 본다
        return None if v == "" else v


@lru_cache
def get_settings() -> Settings:
    return Settings()
