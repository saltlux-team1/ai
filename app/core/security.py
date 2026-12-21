"""Spring → AI 서버 내부 호출 인증.

- Authorization: Bearer {backendServiceToken}
- X-Run-Scope: 백엔드가 발급한 실행 범위 토큰. 서명 방식이 확정되기 전이라 지금은 있는지만 본다.
  토큰은 모델 입력과 로그에 넣지 않는다.
"""

import hmac
from dataclasses import dataclass

from fastapi import Header

from app.core.config import get_settings
from app.core.exceptions import AiServerError, ErrorCode

_BEARER = "Bearer "


@dataclass(frozen=True)
class InternalCall:
    """인증을 통과한 내부 호출의 헤더 값."""

    run_scope: str  # IAPI-012 호출 때 그대로 넘긴다
    trace_id: str

    def __repr__(self) -> str:  # 로그에 토큰이 찍히지 않게
        return f"InternalCall(trace_id={self.trace_id!r})"


def require_backend_call(
    authorization: str | None = Header(default=None),
    x_run_scope: str | None = Header(default=None),
    x_trace_id: str | None = Header(default=None),
) -> InternalCall:
    expected = get_settings().backend_service_token
    if (
        expected is None
        or authorization is None
        or not authorization.startswith(_BEARER)
        or not hmac.compare_digest(
            authorization[len(_BEARER) :].encode(),
            expected.get_secret_value().encode(),
        )
    ):
        raise AiServerError(ErrorCode.SERVICE_UNAUTHORIZED)

    # TODO 서명·만료·회사·건 대조는 X-Run-Scope 형식이 정해지면 (API-045와 같이)
    if not x_run_scope or not x_run_scope.strip():
        raise AiServerError(ErrorCode.RUN_SCOPE_INVALID)

    if not x_trace_id or not x_trace_id.strip():
        raise AiServerError(
            ErrorCode.INVALID_REQUEST,
            errors=[{"field": "X-Trace-Id", "reason": "required"}],
        )

    return InternalCall(run_scope=x_run_scope, trace_id=x_trace_id)
