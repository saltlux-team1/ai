# 순정 BM25 검색 기준선

임베딩·리랭커 같은 검색 방법을 같은 조건에서 비교하기 위한 기준선입니다.
문서 10,000건을 청크 44,561개로 나누고, 답이 있는 90문항으로 검색 점수를 측정합니다.

| 파일 | 하는 일 |
|---|---|
| `make_chunks.py` | 문서 추출본을 청크 파일로 만듭니다. |
| `Bm25.java` | 순정 BM25로 문항마다 청크 상위 1,000개를 찾습니다. |
| `score.py` | 검색 결과를 채점합니다. 어떤 검색 방법의 결과든 같은 형식이면 됩니다. |

아래 명령은 모두 저장소 맨 위 폴더(`pyproject.toml`이 있는 곳)에서 실행합니다.

## 1. 데이터 준비

청크 파일, 질문, 정답 청크 목록은 공개 저장소에 올리지 않습니다. 따로 받아 `data/local/bm25/`에 둡니다. 이 폴더는 커밋되지 않습니다.

| 파일 | 내용 | 한 줄의 모양(지어낸 예) |
|---|---|---|
| `chunks_900-1100.jsonl` | 청크 44,561개 | `{"chunk_id": "DOC-1#001", "doc_id": "DOC-1", "format": "docx", "loc": ["s001"], "start": 0, "end": 980, "text": "..."}` |
| `queries.tsv` | 질문 90개. 문항 ID와 질문 사이는 탭 | `Q-1	연차 신청은 며칠 전까지 해야 하나요?` |
| `qrels.txt` | 정답 청크 목록 | `Q-1 0 DOC-1#001 1` |

## 2. 순정 BM25 실행

JDK 21(JRE만으로는 실행되지 않음)과 `anserini-2.4.0-fatjar.jar`(약 117MB, Lucene 10.5.0 포함)가 필요합니다. [Maven Central](https://repo1.maven.org/maven2/io/anserini/anserini/2.4.0/anserini-2.4.0-fatjar.jar)에서 받아 `data/local/bm25/`에 둡니다.

```bash
java -cp data/local/bm25/anserini-2.4.0-fatjar.jar retrieval/Bm25.java data/local/bm25/chunks_900-1100.jsonl data/local/bm25/queries.tsv data/local/bm25/run_bm25.txt
uv run python retrieval/score.py data/local/bm25/qrels.txt data/local/bm25/run_bm25.txt
```

`score.py`와 `make_chunks.py`는 표준 라이브러리만 씁니다. `uv` 명령이 없으면 `uv run python` 대신 `python`을 씁니다.

- 설정: Lucene `StandardAnalyzer` 기본값, k1=1.2, b=0.75
- 청크 본문만 색인하고 질문은 원문 그대로 검색합니다. 문서 제목은 붙이지 않습니다. 이메일은 제목 줄이 청크 본문에 들어 있습니다.
- 질문에 되풀이된 단어는 나온 횟수만큼 더합니다.

## 3. 기준선 점수

| 지표 | 값 |
|---|---|
| nDCG@10 (대표) | 0.7111 |
| Recall@1 / 3 / 5 | 0.4172 / 0.6024 / 0.6811 |
| Recall@10 / 25 / 100 | 0.7815 / 0.8411 / 0.9189 |
| Precision@5 | 0.2800 |
| MRR@10 | 0.8147 |

- 근거 글자를 하나라도 담은 청크를 정답으로 봅니다. 공백과 표 기호는 뺍니다.
- nDCG@10, Recall, Precision@5는 trec_eval v10.0(`-c`)과 소수 넷째 자리까지 같습니다.
- 청크 파일의 sha256은 `6bc9aac4705d67d0deded5d96833630a25983006878e9c43d3f43117096ea2c8`입니다. 점수가 다르면 먼저 이 값을 확인합니다.

## 4. 다른 검색 방법 비교

1. `chunks_900-1100.jsonl`의 `text` 44,561개를 모두 검색 대상으로 넣습니다.
2. `queries.tsv`의 질문을 그대로 검색해 문항마다 상위 100개 이상을 저장합니다. 순위는 1부터 쓰고, 한 문항 안에서 겹치지 않게 합니다.

   ```text
   문항ID Q0 chunk_id 순위 점수 이름
   ```

3. `score.py`로 채점합니다. 순위 칸만 보고 점수 칸은 쓰지 않습니다. 셋째 인자로 csv 경로를 주면 문항별 점수도 저장합니다.

리랭커는 앞 단계에서 청크를 몇 개 받았는지 함께 적습니다. 순정 BM25의 Recall@25가 0.8411이라, 상위 25개만 넘기면 리랭커의 Recall은 이 값을 넘을 수 없습니다.

## 5. 청크를 다시 만들 때

```bash
uv run python retrieval/make_chunks.py <추출본 폴더> <locations 폴더> data/local/bm25/chunks_900-1100.jsonl
```

- 900~1,100자 안에서 1,000자에 가장 가까운 줄 끝에서 자릅니다. 줄 끝이 없으면 문장 끝, 그다음 공백, 모두 없으면 1,000자에서 자릅니다.
- 겹침은 없습니다. 짧은 문서와 문서 끝에 남은 글은 900자보다 짧을 수 있습니다.
- 추출본과 `locations`도 공개 저장소에 없습니다. 비교할 때는 받은 청크 파일을 그대로 씁니다.
