"""건의 LangSmith 기록 삭제 요청과 응답 DTO (IAPI-011)."""

from pydantic import Field

from app.schemas.common import CamelModel, RequestModel, Scope


class TraceDeletionRequest(RequestModel):
    scope: Scope  # 닫힌 건의 회사·건


class TraceDeletionResponse(CamelModel):
    # LangSmith가 삭제를 접수한 트레이스 수. 실제 삭제는 나중에 끝나므로 다시 부르면 또 셀 수 있다
    deleted_count: int = Field(ge=0)
