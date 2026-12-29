"""초안 그래프의 노드와 검사 함수."""

from typing import Any

from langgraph.runtime import Runtime

from app.agents.alphabot.context import AlphaContext
from app.agents.alphabot.models import DraftAnswer, TaskMode
from app.agents.alphabot.question_graph import question_graph
from app.agents.alphabot.state import DraftState, TaskWork, create_question_state


async def validate_tasks(state: DraftState) -> dict[str, Any]:
    """모델을 부르기 전에 문항이 겹치지 않는지 본다."""
    question_ids = [task.question_id for task in state["tasks"]]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("초안 요청의 문항 ID가 중복되었습니다")
    if any(task.mode != TaskMode.FILL for task in state["tasks"]):
        raise ValueError("초안에는 채움 문항만 전달할 수 있습니다")

    return {}


async def write_answer(
    work: TaskWork, runtime: Runtime[AlphaContext]
) -> dict[str, Any]:
    """문항 하나의 답을 쓴다."""
    final = await question_graph.ainvoke(
        create_question_state(work["task"]), context=runtime.context
    )

    return {
        "results": [final["result"]],
        "ai_calls": final["ai_calls"],
        "tool_calls": final["tool_calls"],
    }


async def collect_answers(state: DraftState) -> dict[str, Any]:
    """빠진 문항이 없는지 보고 요청한 순서로 정리한다."""
    question_ids = [task.question_id for task in state["tasks"]]
    validate_answers(question_ids, state["results"])
    answer_by_id = {answer.question_id: answer for answer in state["results"]}

    return {"answers": [answer_by_id[question_id] for question_id in question_ids]}


def validate_answers(question_ids: list[str], answers: list[DraftAnswer]) -> None:
    """문항마다 답이 하나씩이고, 내용과 출처가 함께 있거나 함께 없어야 한다."""
    answer_ids = [answer.question_id for answer in answers]
    has_duplicate = len(set(answer_ids)) != len(answer_ids)
    if len(answer_ids) != len(question_ids) or has_duplicate:
        raise ValueError("초안의 문항 결과 개수 또는 ID가 올바르지 않습니다")
    if set(answer_ids) != set(question_ids):
        raise ValueError("초안의 문항 결과가 요청 문항과 일치하지 않습니다")

    for answer in answers:
        if (answer.content is None) != (not answer.source_chunk_ids):
            raise ValueError("초안 내용과 출처가 일치하지 않습니다")
