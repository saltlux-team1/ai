"""임베딩 만들기 요청과 응답 DTO (IAPI-001)."""

from enum import StrEnum

from pydantic import Field, field_validator
from pydantic_core import PydanticCustomError

from app.schemas.common import AiCall, CamelModel, RequestModel, Scope

# 공백만 있는 값은 거절한다. 원문이 바뀌지 않게 앞뒤 공백은 잘라 내지 않는다
_HAS_TEXT = r"\S"


class EmbeddingPurpose(StrEnum):
    MATERIAL_INDEX = "material_index"  # 자료 조각 색인 (SRC-003, JOB-02)
    WRITER_TEXT = "writer_text"  # 작성자가 고치거나 더 쓴 글 (KG-003)
    INQUIRY_ANSWER = "inquiry_answer"  # C의 답변 질문·답


class EmbeddingInput(RequestModel):
    ref: str = Field(pattern=_HAS_TEXT)  # 부르는 쪽의 번호. 응답 벡터에 그대로 붙인다
    text: str = Field(pattern=_HAS_TEXT)  # 가린 텍스트 또는 허용된 사람 글


class EmbeddingRequest(RequestModel):
    scope: Scope
    purpose: EmbeddingPurpose
    inputs: list[EmbeddingInput] = Field(min_length=1)

    @field_validator("inputs")
    @classmethod
    def validate_unique_refs(cls, inputs: list[EmbeddingInput]) -> list[EmbeddingInput]:
        # ref가 겹치면 어느 글의 벡터인지 알 수 없다
        if len({i.ref for i in inputs}) != len(inputs):
            raise PydanticCustomError("duplicate_ref", "ref가 겹쳐요")

        return inputs


class EmbeddingVector(CamelModel):
    ref: str
    vector: list[float]


class EmbeddingResponse(CamelModel):
    """vectors는 요청 inputs와 개수·순서가 같다."""

    model: str
    dimension: int
    vectors: list[EmbeddingVector]
    ai_calls: list[AiCall]  # 제공사를 부른 횟수만큼. 백엔드가 ai_calls(TBL-030)에 저장
