"""검색 결과(run 파일)를 정답 청크 목록(qrels)으로 채점한다. 표준 라이브러리만 쓴다.

사용법: python retrieval/score.py <qrels> <run 파일> [문항별 점수를 적을 csv]

qrels 한 줄: 문항ID 0 chunk_id 1
run 한 줄:   문항ID Q0 chunk_id 순위 점수 이름

순위 칸으로 줄을 세우고 점수 칸은 쓰지 않는다. 결과가 없는 문항은 0점으로 평균에 넣는다.
"""

import collections
import csv
import math
import sys

RECALL_AT = (1, 3, 5, 10, 25, 100)


def read_qrels(path):
    gold = collections.defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for line in f:
            question, _, chunk, relevance = line.split()
            if int(relevance) > 0:
                gold[question].add(chunk)
    return gold


def read_run(path):
    ranked = collections.defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            question, _, chunk, rank = line.split()[:4]
            ranked[question].append((int(rank), chunk))
    run = {}
    for question, rows in ranked.items():
        if len({rank for rank, _ in rows}) != len(rows):
            sys.exit(f"{question}: 같은 순위가 두 번 이상 있습니다.")
        chunks = [chunk for _, chunk in sorted(rows)]
        if len(set(chunks)) != len(chunks):
            sys.exit(f"{question}: 같은 chunk_id가 두 번 이상 있습니다.")
        run[question] = chunks
    return run


def score(gold, chunks):
    """문항 하나의 점수. gold는 정답 청크 집합, chunks는 순위대로 놓은 청크 목록."""
    hit = [chunk in gold for chunk in chunks]
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hit[:10]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    row = {"nDCG@10": dcg / ideal}
    row.update({f"Recall@{k}": sum(hit[:k]) / len(gold) for k in RECALL_AT})
    row["Precision@5"] = sum(hit[:5]) / 5
    row["MRR@10"] = next((1 / (i + 1) for i, h in enumerate(hit[:10]) if h), 0.0)
    return row


def main(qrels_path, run_path, csv_path=None):
    gold, run = read_qrels(qrels_path), read_run(run_path)
    rows = {question: score(gold[question], run.get(question, [])) for question in gold}
    names = list(next(iter(rows.values())))
    print(f"문항 {len(rows)}개")
    for name in names:
        print(f"{name:12s} {sum(row[name] for row in rows.values()) / len(rows):.4f}")
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["문항", *names])
            writer.writerows(
                [question, *row.values()] for question, row in rows.items()
            )


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(*sys.argv[1:])
