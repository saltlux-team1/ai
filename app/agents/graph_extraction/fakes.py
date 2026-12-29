"""요청의 예시 자료를 그대로 묶는 가짜 그래프 추출 (IAPI-002)."""

from app.schemas.graph_extraction import Fact, GraphExtractionRequest


def extract_fixture_facts(request: GraphExtractionRequest) -> list[Fact]:
    """FAKE_AI에서 테스트용 '항목 이름: 값' 줄을 실제 요청에서 읽는다."""
    sources: dict[tuple[str, str], list[str]] = {}
    for chunk in request.chunks:
        for line in chunk.text.splitlines():
            item, separator, value = line.partition(":")
            if separator and item.strip() and value.strip():
                sources.setdefault((item.strip(), value.strip()), []).append(
                    chunk.chunk_id
                )

    return [
        Fact(
            question_id=question.question_id,
            item=question.name,
            value=value,
            source_chunk_ids=list(dict.fromkeys(chunk_ids)),
        )
        for question in request.questions
        for (item, value), chunk_ids in sources.items()
        if item == question.name
    ]
