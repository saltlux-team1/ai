"""AI 서버 진입점. 실행: uv run fastapi dev app/main.py"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import (
    beta_answers,
    drafts,
    embeddings,
    eval_gradings,
    eval_records,
    followups,
    graph_extractions,
    latest_groupings,
    trace_deletions,
)
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    # LLM·그래프 같은 객체는 여기서 한 번만 만들어 app.state에 둔다
    yield


app = FastAPI(title="나갈게 AI 서버", version="0.1.0", lifespan=lifespan)
register_exception_handlers(app)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# 라우터 등록 (기능별로 한 줄씩 추가)
app.include_router(beta_answers.router, prefix="/internal/v1")
app.include_router(drafts.router, prefix="/internal/v1")
app.include_router(embeddings.router, prefix="/internal/v1")
app.include_router(eval_gradings.router, prefix="/internal/v1")
app.include_router(eval_records.router, prefix="/internal/v1")
app.include_router(followups.router, prefix="/internal/v1")
app.include_router(graph_extractions.router, prefix="/internal/v1")
app.include_router(latest_groupings.router, prefix="/internal/v1")
app.include_router(trace_deletions.router, prefix="/internal/v1")
