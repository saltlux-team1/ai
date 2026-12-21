from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from app.agents.alphabot.state import AgentState, initial_agent_state


def test_single_question_state_accumulates_messages_and_stays_isolated():
    task = {
        "task_id": "q-1",
        "question_id": "q-1",
        "section": "거래처",
        "name": "주요 거래처 단가",
        "required": True,
        "mode": "채움",
        "existing_content": None,
    }

    graph = StateGraph(AgentState)
    graph.add_node(
        "read_question",
        lambda state: {"messages": [HumanMessage(content=state["task"]["name"])]},
    )
    graph.add_edge(START, "read_question")
    graph.add_edge("read_question", END)
    agent = graph.compile()

    first_input = initial_agent_state(task)
    first_input["messages"] = [HumanMessage(content="시작")]
    first = agent.invoke(first_input)
    second = agent.invoke(initial_agent_state(task))

    assert [message.content for message in first["messages"]] == ["시작", "주요 거래처 단가"]
    assert [message.content for message in second["messages"]] == ["주요 거래처 단가"]
    assert first["tool_count"] == second["tool_count"] == 0
    assert first["refs"] == second["refs"] == {}
    first["refs"]["E1"] = {"kind": "chunk", "id": "7002", "date": "2026-11-03"}
    assert second["refs"] == {}
