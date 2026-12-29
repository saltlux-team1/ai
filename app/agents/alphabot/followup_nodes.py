"""보완 질문 그래프의 노드와 검사 함수."""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.runtime import Runtime

from app.agents.alphabot.context import AlphaContext
from app.agents.alphabot.llm import AlphaModel
from app.agents.alphabot.models import (
    FollowupAction,
    FollowupResult,
    Task,
    TaskMode,
    WrittenItem,
)
from app.agents.alphabot.outputs import AnswerStatus
from app.agents.alphabot.prompts.messages import (
    QUESTION_CORRECTION,
    QUESTION_VERSION,
    SELECT_CORRECTION,
    SELECT_VERSION,
    build_question_messages,
    build_select_messages,
)
from app.agents.alphabot.question_graph import question_graph
from app.agents.alphabot.records import CallRecorder
from app.agents.alphabot.state import FollowupState, TaskWork, create_question_state
from app.agents.alphabot.validators import (
    find_known_content,
    parse_question,
    parse_selected_ids,
)

# ====================================
# 노드
# ====================================


async def select_related(
    state: FollowupState, runtime: Runtime[AlphaContext]
) -> dict[str, Any]:
    """반려면 사유와 관련된 작성 항목을 골라 질문할 항목에 더한다."""
    reason = state["rejection_reason"]
    items = state["written_items"]
    if reason is None or not items:
        return {}

    recorder = CallRecorder(runtime.context, owner="select")
    model = runtime.context.deps.model
    selected_ids = await _call_with_correction(
        lambda messages: recorder.run(model.select_related(messages), SELECT_VERSION),
        build_select_messages(reason, items),
        parse=parse_selected_ids,
        correction=SELECT_CORRECTION,
    )
    # 요청에 있던 항목만 남겨 모델이 지어낸 ID를 버린다
    related = [
        _to_ask_task(item, reason)
        for item in items
        if item.work_item_id in selected_ids
    ]

    return {"tasks": state["tasks"] + related, "ai_calls": recorder.ai_calls}


async def plan_item(work: TaskWork, runtime: Runtime[AlphaContext]) -> dict[str, Any]:
    """항목 하나를 채울지, 질문할지, 결과에서 뺄지 정한다."""
    task = work["task"]
    final = await question_graph.ainvoke(
        create_question_state(task), context=runtime.context
    )
    output = final["output"]
    answer = final["result"]
    records = {"ai_calls": final["ai_calls"], "tool_calls": final["tool_calls"]}

    if task.mode == TaskMode.FILL_OR_ASK:
        # 어느 값이 맞는지 고르게 하는 질문은 만들지 않기로 해서 결과에서 뺀다
        if output.status == AnswerStatus.CONFLICT:
            return records | {"omitted_ids": [task.task_id]}

        if answer.content is not None:
            fill = FollowupResult(
                task.task_id,
                FollowupAction.FILL,
                content=answer.content,
                source_chunk_ids=answer.source_chunk_ids,
            )

            return records | {"results": [fill]}

    # 문항 그래프가 매긴 번호 다음부터 이어서 기록한다
    recorder = CallRecorder(
        runtime.context, owner=task.task_id, previous_count=len(final["ai_calls"])
    )
    known = find_known_content(final["refs"], output)
    question = await _write_question(
        task, known, model=runtime.context.deps.model, recorder=recorder
    )
    ask = FollowupResult(task.task_id, FollowupAction.ASK, question=question)

    return {
        "results": [ask],
        "ai_calls": final["ai_calls"] + recorder.ai_calls,
        "tool_calls": final["tool_calls"],
    }


async def collect_results(state: FollowupState) -> dict[str, Any]:
    """빠진 항목이 없는지 보고 요청한 순서로 정리한다."""
    validate_results(state["tasks"], state["results"], state["omitted_ids"])
    result_by_id = {result.work_item_id: result for result in state["results"]}

    return {
        "ordered_results": [
            result_by_id[task.task_id]
            for task in state["tasks"]
            if task.task_id in result_by_id
        ]
    }


# ====================================
# 모델 호출, 검사
# ====================================


async def _write_question(
    task: Task, known: str | None, *, model: AlphaModel, recorder: CallRecorder
) -> str:
    return await _call_with_correction(
        lambda messages: recorder.run(model.write_question(messages), QUESTION_VERSION),
        build_question_messages(task, known),
        parse=parse_question,
        correction=QUESTION_CORRECTION,
    )


async def _call_with_correction[T](
    call: Callable[[list[BaseMessage]], Awaitable[AIMessage]],
    messages: list[BaseMessage],
    *,
    parse: Callable[[AIMessage], T],
    correction: str,
) -> T:
    """형식이 틀리면 한 번만 다시 요청한다. 그래도 틀리면 ValueError."""
    message = await call(messages)
    try:
        return parse(message)
    except ValueError:
        retried = await call([*messages, message, HumanMessage(correction)])

        return parse(retried)


def validate_results(
    tasks: list[Task], results: list[FollowupResult], omitted_ids: list[str]
) -> None:
    """항목마다 결과가 하나이거나 빠졌는지, 이미 쓴 글을 채우려 하지 않는지 본다."""
    modes = {task.task_id: task.mode for task in tasks}
    handled_ids = [result.work_item_id for result in results] + omitted_ids
    has_duplicate = len(handled_ids) != len(set(handled_ids))
    if has_duplicate or set(handled_ids) != set(modes):
        raise ValueError("보완 질문 결과의 항목 ID가 요청과 일치하지 않습니다")

    for result in results:
        _validate_result(result, modes[result.work_item_id])


def _validate_result(result: FollowupResult, mode: TaskMode) -> None:
    if result.action == FollowupAction.ASK:
        if not result.question:
            raise ValueError("질문 결과에 질문이 없습니다")
        return

    if mode != TaskMode.FILL_OR_ASK:
        raise ValueError("작성된 항목에 채움 결과가 나왔습니다")
    if not result.content or not result.source_chunk_ids:
        raise ValueError("채움 결과에 내용 또는 출처가 없습니다")


def _to_ask_task(item: WrittenItem, reason: str) -> Task:
    return Task(
        task_id=item.work_item_id,
        question_id=item.question_id,
        section=None,
        name=item.name,
        mode=TaskMode.ASK,
        existing_content=item.content,
        rejection_reason=reason,
    )
