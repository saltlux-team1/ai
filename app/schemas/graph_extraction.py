from datetime import date
from typing import Annotated, Self

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from app.schemas.common import BIGINT_ID, AiCall, CamelModel, RequestModel, Scope


def _check_bigint(value: str) -> str:
    if int(value) > 2**63 - 1:
        raise ValueError("ID is outside the bigint range")
    return value


BigintId = Annotated[str, Field(pattern=BIGINT_ID), AfterValidator(_check_bigint)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class MaterialChunk(RequestModel):
    chunk_id: BigintId
    text: Text
    location: Text


class FormQuestion(RequestModel):
    question_id: BigintId
    section: str | None = None
    name: Text
    required: bool


class GraphExtractionRequest(RequestModel):
    scope: Scope
    material_id: BigintId
    chunks: list[MaterialChunk]
    questions: list[FormQuestion]

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len({chunk.chunk_id for chunk in self.chunks}) != len(self.chunks):
            raise ValueError("chunkId must be unique")
        if len({question.question_id for question in self.questions}) != len(
            self.questions
        ):
            raise ValueError("questionId must be unique")
        return self


class Fact(CamelModel):
    question_id: BigintId
    item: Text
    value: Text
    decided_on: date | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    source_chunk_ids: list[BigintId] = Field(min_length=1)


class GraphExtractionResponse(CamelModel):
    facts: list[Fact] = Field(default_factory=list)
    ai_calls: list[AiCall] = Field(default_factory=list)
