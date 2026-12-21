r"""
실제 LLM과 고정 근거 1개로 문항 에이전트를 수동으로 확인한다. 
실행: .venv\Scripts\python.exe -m scripts.smoke_alphabot_llm
실제 OpenAI API 호출이 발생한다.
"""

from langchain_core.messages import AIMessage

from app.agents.alphabot.live_model import create_live_model
from app.agents.alphabot.question_agent import EvidenceCandidate, build_question_agent
from app.agents.alphabot.state import Task, initial_agent_state


def fixed_search(query: str) -> list[EvidenceCandidate]:
    print("검색어:", query)
    return [
        {
            "kind": "chunk",
            "id": "7002",
            "text": "정기 회의는 월요일 오전 9시에 진행한다.",
            "date": None,
        }
    ]


def main() -> None:
    task: Task = {
        "task_id": "smoke-q-1",
        "question_id": "smoke-q-1",
        "section": "회의",
        "name": "정기 회의 시간",
        "required": True,
        "mode": "채움",
        "existing_content": None,
    }
    graph = build_question_agent(create_live_model(), fixed_search)
    result = graph.invoke(initial_agent_state(task))

    usage = {"input_tokens": 0, "output_tokens": 0}
    for message in result["messages"]:
        if isinstance(message, AIMessage) and message.usage_metadata:
            usage["input_tokens"] += message.usage_metadata.get("input_tokens", 0)
            usage["output_tokens"] += message.usage_metadata.get("output_tokens", 0)

    print("검색 횟수:", result["tool_count"])
    print("검증된 문항 결과:", result["result"])
    print("LLM 토큰 사용량:", usage)


if __name__ == "__main__":
    main()
