"""베타봇 도구. 모델에는 스키마만 넘기고 실행은 그래프의 find_evidence 노드가 한다"""

from pydantic import BaseModel, ConfigDict, Field


class FindEvidence(BaseModel):
    """검색 문장을 바꿔 인수인계 근거를 다시 찾는다."""  # 모델에 보이는 도구 설명

    model_config = ConfigDict(title="find_evidence")  # 도구 이름

    query: str = Field(description="새 검색 문장")


FIND_EVIDENCE = "find_evidence"
