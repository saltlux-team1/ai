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

    # 서버 간 인증
    backend_service_token: SecretStr | None = None  # Spring → AI 서버
    ai_service_token: SecretStr | None = None  # AI 서버 → Spring (IAPI-012)
    run_scope_secret: SecretStr | None = None
    backend_base_url: str = "http://localhost:8080"

    # LLM (OpenAI)
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-large"
    openai_timeout_seconds: float = 30.0
    llm_retry_attempts: int = 2
    llm_retry_wait_seconds: float = 1.0
    # 호출 비용 계산용 단가 (USD / 100만 토큰). 모델을 바꾸면 같이 고친다
    openai_input_usd_per_mtok: float = 0.0
    openai_output_usd_per_mtok: float = 0.0

    # 리랭커 (제공사 미정)
    reranker_api_key: SecretStr | None = None

    # LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "nagalge-ai"

    @field_validator(
        "backend_service_token",
        "ai_service_token",
        "run_scope_secret",
        "openai_api_key",
        "reranker_api_key",
        "langsmith_api_key",
        mode="before",
    )
    @classmethod
    def empty_is_none(cls, v):
        # .env에 `KEY=`처럼 비워 둔 값은 없음으로 본다
        return None if v == "" else v


@lru_cache
def get_settings() -> Settings:
    return Settings()
