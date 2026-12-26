"""Aggregate the three runs and compare their scores on paired questions."""

import argparse
import json
import tomllib
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import ttest_rel

from retrieval.score import read_qrels, read_run, score
from retrieval.sparse_retrieval import CONFIG, read_questions

QUESTION_TYPES = {"S": "단순", "C": "결합", "V": "변경"}


def question_type(question):
    return QUESTION_TYPES[question.rsplit("-", 2)[-2]]


def paired_difference(candidate, baseline, confidence):
    differences = candidate - baseline
    if np.all(differences == 0):
        return {"difference": 0.0, "p": 1.0, "interval": [0.0, 0.0]}
    test = ttest_rel(candidate, baseline, alternative="two-sided")
    interval = test.confidence_interval(confidence_level=confidence)
    return {
        "difference": float(differences.mean()),
        "p": float(test.pvalue),
        "interval": [float(interval.low), float(interval.high)],
    }


def compare(gold, questions, runs, evaluation):
    question_ids = [question for question, _ in questions]
    if set(question_ids) != gold.keys() or len(question_ids) != len(gold):
        raise ValueError("질문과 정답 목록의 문항 ID가 일치하지 않습니다.")
    groups = {question: question_type(question) for question in question_ids}
    if Counter(groups.values()) != dict.fromkeys(
        QUESTION_TYPES.values(), len(question_ids) // len(QUESTION_TYPES)
    ):
        raise ValueError("문항 유형별 개수가 실험 설계와 다릅니다.")

    metrics = evaluation["metrics"]
    report = {}
    by_method = {}
    for method, run in runs.items():
        if run.keys() - gold.keys():
            raise ValueError(f"{method} 결과에 평가 대상이 아닌 문항이 있습니다.")
        rows = {q: score(gold[q], run.get(q, [])) for q in question_ids}
        by_method[method] = rows
        report[method] = {
            group: {
                metric: mean(rows[q][metric] for q in members) for metric in metrics
            }
            for group, members in {
                "전체": question_ids,
                **{
                    label: [q for q in question_ids if groups[q] == label]
                    for label in QUESTION_TYPES.values()
                },
            }.items()
        }

    paired = {}
    for method in ("sparse", "rrf"):
        paired[method] = {
            metric: paired_difference(
                np.array([by_method[method][q][metric] for q in question_ids]),
                np.array([by_method["bm25"][q][metric] for q in question_ids]),
                evaluation["confidence_level"],
            )
            for metric in metrics
        }
    return {"scores": report, "paired_vs_bm25": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qrels", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("bm25", type=Path)
    parser.add_argument("sparse", type=Path)
    parser.add_argument("rrf", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    questions = read_questions(args.queries)
    if len(questions) != config["data"]["questions"]:
        raise ValueError("질문 수가 실험 설정과 다릅니다.")
    runs = {name: read_run(getattr(args, name)) for name in ("bm25", "sparse", "rrf")}
    print(
        json.dumps(
            compare(read_qrels(args.qrels), questions, runs, config["evaluation"]),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
