"""알파봇 도구. 모델에는 형식만 넘기고 실행은 그래프의 find_evidence 노드가 한다."""

from pydantic import BaseModel, ConfigDict


class FindEvidence(BaseModel):
    """문항에 답할 근거를 찾습니다. 검색 문장만 입력하세요."""  # 모델에 보이는 도구 설명

    model_config = ConfigDict(title="find_evidence")  # 도구 이름

    query_text: str


FIND_EVIDENCE = "find_evidence"
