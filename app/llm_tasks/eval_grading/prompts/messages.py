"""평가 채점 메시지 조립 (IAPI-009). 지시문은 eval-grading-*.system.md에 있다."""

import json
from pathlib import Path

from app.llm_tasks.eval_grading.models import GradingFact
from app.schemas.eval_grading import EvalGradingRequest

# 지시문 파일 이름이자 aiCalls의 promptVersion. 지시문을 바꾸면 함께 올린다
PROMPT_VERSION = "eval-grading-v1"

_PROMPT_PATH = Path(__file__).parent / f"{PROMPT_VERSION}.system.md"

# 파일 끝 줄바꿈은 지시문이 아니므로 뺀다
SYSTEM_PROMPT = _PROMPT_PATH.read_text(encoding="utf-8").removesuffix("\n")


def build_user_prompt(request: EvalGradingRequest, facts: list[GradingFact]) -> str:
    """질문, 답, 번호를 매긴 사실을 JSON으로 만든다. 모델은 이 번호로 판정을 돌려준다."""
    numbered_facts = [
        {"index": index, "kind": fact.kind.value, "fact": fact.text}
        for index, fact in enumerate(facts)
    ]

    return json.dumps(
        {
            "question": request.question,
            "expectedAnswer": request.expected_answer,
            "facts": numbered_facts,
            "answer": request.answer,
        },
        ensure_ascii=False,
    )
