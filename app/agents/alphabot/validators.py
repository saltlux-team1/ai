"""모델 출력을 읽고 코드 규칙으로 검사한다.

틀리면 ValueError를 낸다. 서비스가 AI_OUTPUT_INVALID로 바꾼다.
"""

import re

from langchain_core.messages import AIMessage
from pydantic import BaseModel, ValidationError

from app.agents.alphabot.models import DraftAnswer, ShownEvidence, Task
from app.agents.alphabot.outputs import (
    AnswerOutput,
    AnswerStatus,
    EvidenceLabel,
    QuestionOutput,
    SelectionOutput,
)
from app.agents.alphabot.tools import FIND_EVIDENCE
from app.schemas.common import EvidenceKind

MAX_SEARCHES = 2  # 문항 하나의 최대 검색 횟수
QUESTION_MAX_CHARS = 200

# 모델에 보여 준 E번호나 자료 조각 ID가 질문에 섞였는지 본다
_INTERNAL_ID = re.compile(
    r"(?<![A-Za-z0-9])[EC][0-9]+(?![0-9])|chunk\s*:", re.IGNORECASE
)

# ====================================
# 검색 요청
# ====================================


def validate_search_request(message: AIMessage, search_count: int) -> None:
    """첫 호출은 반드시 검색하고, 한 번에 하나씩 최대 횟수까지만 검색한다."""
    if search_count == 0 and not message.tool_calls:
        raise ValueError("첫 모델 호출에서 검색을 요청하지 않았습니다")

    is_over_limit = search_count >= MAX_SEARCHES and message.tool_calls
    if len(message.tool_calls) > 1 or is_over_limit:
        raise ValueError("검색 호출 한도를 넘었습니다")


def parse_query_text(message: AIMessage) -> str:
    """검색 요청에서 검색 문장을 꺼낸다."""
    call = message.tool_calls[0]
    query_text = call["args"].get("query_text")
    is_valid_query = isinstance(query_text, str) and query_text.strip()
    if call["name"] != FIND_EVIDENCE or not is_valid_query:
        raise ValueError("검색 도구 입력이 올바르지 않습니다")

    return query_text


# ====================================
# 문항 답
# ====================================


def parse_answer(message: AIMessage) -> AnswerOutput:
    if not _get_text(message).strip():
        raise ValueError("모델의 최종 답변이 비어 있습니다")

    return _parse(message, AnswerOutput, "모델의 최종 답변 형식이 올바르지 않습니다")


def to_draft_answer(
    task: Task, refs: dict[str, ShownEvidence], output: AnswerOutput
) -> DraftAnswer:
    """모델 라벨은 참고만 하고, 채울지와 출처 ID는 코드가 정한다."""
    empty = DraftAnswer(task.question_id, content=None, source_chunk_ids=[])
    if not _has_answer(output):
        return empty

    used = _find_used_chunks(refs, output)
    # '일부' 근거만으로는 채우지 않는다
    if not any(label == EvidenceLabel.ANSWERED for _, label in used):
        return empty

    chunk_ids = list(dict.fromkeys(chunk_id for chunk_id, _ in used))

    return DraftAnswer(task.question_id, output.answer.strip(), chunk_ids)


def find_known_content(
    refs: dict[str, ShownEvidence], output: AnswerOutput
) -> str | None:
    """질문을 좁히는 데 쓸, 자료에서 확인한 내용.

    저장하지 않으므로 '일부' 근거도 인정한다.
    """
    if not _has_answer(output) or not _find_used_chunks(refs, output):
        return None

    return output.answer.strip()


def _has_answer(output: AnswerOutput) -> bool:
    return output.status == AnswerStatus.FILLED and bool(output.answer.strip())


def _find_used_chunks(
    refs: dict[str, ShownEvidence], output: AnswerOutput
) -> list[tuple[str, EvidenceLabel]]:
    """답에 쓴 자료 조각의 ID와 라벨. 모델이 지어낸 번호는 뺀다."""
    labels = {item.ref: item.label for item in output.evidence}
    used: list[tuple[str, EvidenceLabel]] = []
    for alias in output.used_refs:
        shown = refs.get(alias)
        label = labels.get(alias)
        if shown is None or shown.kind != EvidenceKind.CHUNK:
            continue
        if label in (EvidenceLabel.ANSWERED, EvidenceLabel.PARTIAL):
            used.append((shown.id, label))

    return used


# ====================================
# 보완 질문
# ====================================


def parse_selected_ids(message: AIMessage) -> set[str]:
    """모델이 고른 항목 ID. 요청에 없던 ID가 섞여 있을 수 있다."""
    output = _parse(
        message, SelectionOutput, "관련 항목 고르기 출력 형식이 올바르지 않습니다"
    )

    return {item.work_item_id for item in output.related}


def parse_question(message: AIMessage) -> str:
    output = _parse(message, QuestionOutput, "질문 출력 형식이 올바르지 않습니다")

    question = output.question.strip()
    if not question:
        raise ValueError("질문이 비어 있습니다")
    if len(question) > QUESTION_MAX_CHARS:
        raise ValueError("질문이 200자를 넘었습니다")
    if "?" not in question:
        raise ValueError("질문에 물음표가 없습니다")
    if _INTERNAL_ID.search(question):
        raise ValueError("질문에 내부 번호가 들어 있습니다")

    return question


# ====================================
# 공통
# ====================================


def _parse[T: BaseModel](message: AIMessage, output_type: type[T], error: str) -> T:
    try:
        return output_type.model_validate_json(_get_text(message))
    except ValidationError as e:
        raise ValueError(error) from e


def _get_text(message: AIMessage) -> str:
    """문자열이나 Responses API의 텍스트 블록에서 글자만 모은다."""
    content = message.content
    if isinstance(content, str):
        return content

    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str) or block.get("type") == "text"
    )
