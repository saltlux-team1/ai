"""공통 오류 응답. API 명세(DEC-030) 형식을 따른다.

    {"statusCode", "businessCode", "message", "traceId", "retryable", "errors"?}

코드에서는 raise AiServerError(ErrorCode.XXX)만 하면 된다. 새 코드는 ErrorCode에 한 줄 추가한다.
"""

import logging
from dataclasses import dataclass
from enum import Enum

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


_RETRY_LATER = "지금은 처리할 수 없어요. 잠시 뒤 다시 시도해 주세요."


@dataclass(frozen=True, eq=False)  # eq=False: 값이 같아도 서로 다른 코드로 취급
class _Spec:
    status: int
    message: str
    retryable: bool


class ErrorCode(Enum):
    """API 명세 '오류 코드' 표와 같게 유지한다. (HTTP 상태, 메시지, 재시도 가능)"""

    SERVICE_UNAUTHORIZED = _Spec(401, "서비스 토큰이 맞지 않아요.", False)
    RUN_SCOPE_INVALID = _Spec(401, "실행 범위 토큰이 맞지 않거나 끝났어요.", False)
    GRAPH_SCOPE_MISMATCH = _Spec(403, "요청이 허용된 실행 범위와 달라요.", False)
    HANDOVER_UNAVAILABLE = _Spec(409, "건이 종료되어 실행을 멈췄어요.", False)
    IDEMPOTENCY_CONFLICT = _Spec(409, "같은 요청 키로 다른 내용을 보냈어요.", False)
    GRAPH_SCOPE_REQUIRED = _Spec(
        422, "그래프 요청에 회사 ID와 건 ID가 필요해요.", False
    )
    INVALID_REQUEST = _Spec(422, "요청 본문이 계약과 맞지 않아요.", False)
    INTERNAL = _Spec(500, "문제가 생겼어요. 다시 시도해 주세요.", False)
    AI_ANSWER_INCOMPLETE = _Spec(
        502, "답을 끝까지 받지 못했어요. 다시 물어봐 주세요.", True
    )
    AI_OUTPUT_INVALID = _Spec(502, "모델 출력 형식이 맞지 않아요.", True)
    AI_UNAVAILABLE = _Spec(503, _RETRY_LATER, True)
    EVIDENCE_STORE_UNAVAILABLE = _Spec(503, "근거 저장소를 읽지 못했어요.", True)
    AI_PROVIDER_LIMIT = _Spec(503, _RETRY_LATER, True)  # noqa: PIE796 (eq=False라 별개 코드)
    AI_PROVIDER_UNCONFIGURED = _Spec(503, _RETRY_LATER, False)
    LANGSMITH_UNAVAILABLE = _Spec(503, "LangSmith에 연결하지 못했어요.", True)
    AI_TIMEOUT = _Spec(504, "답변 시간이 지났어요. 다시 시도해 주세요.", True)
    LANGSMITH_TIMEOUT = _Spec(504, "LangSmith 응답이 시간 안에 오지 않았어요.", True)

    @property
    def status(self) -> int:
        return self.value.status

    @property
    def message(self) -> str:
        return self.value.message

    @property
    def retryable(self) -> bool:
        return self.value.retryable


class AiServerError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        detail: str | None = None,
        errors: list[dict] | None = None,
    ):
        super().__init__(detail or code.message)
        self.code = code
        self.detail = detail  # 로그용. 응답 message는 명세 문구를 쓴다
        self.errors = errors or []


def error_body(
    request: Request, code: ErrorCode, errors: list[dict] | None = None
) -> dict:
    body = {
        "statusCode": code.status,
        "businessCode": code.name,
        "message": code.message,
        "traceId": request.headers.get("X-Trace-Id"),
        "retryable": code.retryable,
    }
    if errors:
        body["errors"] = errors
    return body


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AiServerError)
    async def handle_ai_server_error(request: Request, e: AiServerError):
        logger.warning(
            "%s %s: %s", request.url.path, e.code.name, e.detail or e.code.message
        )
        return JSONResponse(
            status_code=e.code.status, content=error_body(request, e.code, e.errors)
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, e: RequestValidationError):
        # errors에는 칸 위치와 이유만 넣고 입력값은 넣지 않는다
        errors = [
            {
                "field": ".".join(str(p) for p in err["loc"] if p != "body"),
                "reason": "required" if err["type"] == "missing" else err["type"],
            }
            for err in e.errors()
        ]
        scope_missing = any(
            x["reason"] == "required" and x["field"].startswith("scope") for x in errors
        )
        code = (
            ErrorCode.GRAPH_SCOPE_REQUIRED
            if scope_missing
            else ErrorCode.INVALID_REQUEST
        )
        return JSONResponse(
            status_code=code.status, content=error_body(request, code, errors)
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, e: Exception):
        logger.exception("예상하지 못한 오류: %s", request.url.path)
        return JSONResponse(
            status_code=500, content=error_body(request, ErrorCode.INTERNAL)
        )
