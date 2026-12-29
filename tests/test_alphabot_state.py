from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from app.agents.alphabot.models import ShownEvidence
from app.agents.alphabot.state import QuestionState, create_question_state
from app.schemas.common import EvidenceKind
from tests.alphabot_helpers import make_task


def test_문항_state는_메시지를_덧붙이고_다른_문항과_섞이지_않음():
    task = make_task(name="주요 거래처 단가")

    graph = StateGraph(QuestionState)
    graph.add_node(
        "read_question",
        lambda state: {"messages": [HumanMessage(state["task"].name)]},
    )
    graph.add_edge(START, "read_question")
    graph.add_edge("read_question", END)
    compiled = graph.compile()

    first_input = create_question_state(task)
    first_input["messages"] = [HumanMessage("시작")]
    first = compiled.invoke(first_input)
    second = compiled.invoke(create_question_state(task))

    first_texts = [message.content for message in first["messages"]]
    second_texts = [message.content for message in second["messages"]]
    assert first_texts == ["시작", "주요 거래처 단가"]
    assert second_texts == ["주요 거래처 단가"]
    assert first["search_count"] == second["search_count"] == 0
    assert first["refs"] == second["refs"] == {}
    first["refs"]["E1"] = ShownEvidence(EvidenceKind.CHUNK, "7002")
    assert second["refs"] == {}
