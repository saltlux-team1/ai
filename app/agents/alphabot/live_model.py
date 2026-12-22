"""
문항 에이전트에 사용할 실제 OpenAI 모델을 만든다.
"""

from langchain_openai import ChatOpenAI

from app.core.config import Settings, get_settings


def create_live_model(settings: Settings | None = None) -> ChatOpenAI:
    """설정의 모델과 API 키를 읽는다. 키는 메시지나 로그에 넣지 않는다."""

    settings = settings or get_settings()
    if settings.openai_api_key is None:
        raise ValueError("OPENAI_API_KEY 환경 변수 또는 .env 값이 필요합니다")

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.openai_timeout_seconds,
        max_retries=max(0, settings.llm_retry_attempts - 1),
    )
