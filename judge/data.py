"""채점 입력 csv 읽기. 숨은 정답(label, fail_pattern)은 읽자마자 채점할 내용과 나눈다."""

import csv
from dataclasses import dataclass
from pathlib import Path

from app.schemas.eval_judge import GoldFact, Metric
from app.services.eval_scoring import parse_facts

TRAP_TYPE = "함정"
QUESTION_TYPES = {"단순", "결합", "변경", TRAP_TYPE}
FACT_COLUMNS = {Metric.ACCURACY: "gold_facts", Metric.COMPLETENESS: "필수 사실"}
EVIDENCE_COLUMN = "근거 조각"


@dataclass(frozen=True)
class AnswerRow:
    """채점할 답 하나. 숨은 정답은 이 안에 없으므로 프롬프트에 섞일 수 없다."""

    answer_id: str
    item_id: str
    is_trap: bool
    question: str
    answer: str
    evidence: str = ""  # Faithfulness만
    facts: tuple[GoldFact, ...] = ()  # Accuracy, Completeness만


@dataclass(frozen=True)
class Dataset:
    rows: list[AnswerRow]
    labels: dict[str, str]  # answer_id → wrong·right. 채점이 끝난 뒤에만 쓴다
    fail_patterns: dict[str, str]  # answer_id → 틀리게 만든 방식. 놓친 답 분석용


def load_dataset(path: Path, metric: Metric) -> Dataset:
    content_column = FACT_COLUMNS.get(metric, EVIDENCE_COLUMN)
    needed = ["answer_id", "item_id", "문항 유형", "질문", "answer_text"]
    needed += [content_column, "label", "fail_pattern"]
    rows: list[AnswerRow] = []
    labels: dict[str, str] = {}
    fail_patterns: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if missing := [c for c in needed if c not in (reader.fieldnames or [])]:
            raise ValueError(f"{path.name}에 칸이 없음: {', '.join(missing)}")
        for line in reader:
            answer_id = line["answer_id"].strip()
            if answer_id in labels:
                raise ValueError(f"answer_id가 겹침: {answer_id}")
            question_type = line["문항 유형"].strip()
            if question_type not in QUESTION_TYPES:
                raise ValueError(f"{answer_id}: 모르는 문항 유형 {question_type!r}")
            for column in ("질문", "answer_text", content_column):
                if not line[column].strip():
                    raise ValueError(f"{answer_id}: {column} 칸이 비어 있음")
            content = line[content_column]
            has_facts = metric in FACT_COLUMNS
            rows.append(
                AnswerRow(
                    answer_id=answer_id,
                    item_id=line["item_id"].strip(),
                    is_trap=question_type == TRAP_TYPE,
                    question=line["질문"],
                    answer=line["answer_text"],
                    evidence="" if has_facts else content,
                    facts=tuple(parse_facts(content)) if has_facts else (),
                )
            )
            labels[answer_id] = line["label"].strip()
            fail_patterns[answer_id] = (line["fail_pattern"] or "").strip()
    return Dataset(rows, labels, fail_patterns)
