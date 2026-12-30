"""모델 출력 형식과 자료 근거 검증 (IAPI-002)."""

from pydantic import BaseModel, ValidationError

from app.core.exceptions import AiServerError, ErrorCode
from app.schemas.graph_extraction import Fact, GraphExtractionRequest


class ModelMetadata(BaseModel):
    key: str
    value: str


class ModelFact(BaseModel):
    question_id: str
    value: str
    decided_on: str | None
    metadata: list[ModelMetadata]
    source_chunk_ids: list[str]


class ModelExtraction(BaseModel):
    facts: list[ModelFact]


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def validate_model_facts(
    request: GraphExtractionRequest, extraction: ModelExtraction
) -> list[Fact]:
    questions = {question.question_id: question.name for question in request.questions}
    chunks = {
        chunk.chunk_id: _normalize_whitespace(chunk.text) for chunk in request.chunks
    }
    facts = []
    for fact in extraction.facts:
        if fact.question_id not in questions:
            raise AiServerError(
                ErrorCode.AI_OUTPUT_INVALID, detail="unknown question ID"
            )
        sources = list(dict.fromkeys(fact.source_chunk_ids))
        value = _normalize_whitespace(fact.value)
        if (
            not sources
            or not value
            or any(source not in chunks for source in sources)
            or not any(value in chunks[source] for source in sources)
        ):
            raise AiServerError(
                ErrorCode.AI_OUTPUT_INVALID, detail="invalid fact sources"
            )
        try:
            facts.append(
                Fact(
                    question_id=fact.question_id,
                    item=questions[fact.question_id],
                    value=fact.value,
                    decided_on=fact.decided_on,
                    metadata={entry.key: entry.value for entry in fact.metadata},
                    source_chunk_ids=sources,
                )
            )
        except ValidationError as exc:
            raise AiServerError(ErrorCode.AI_OUTPUT_INVALID) from exc

    return facts
