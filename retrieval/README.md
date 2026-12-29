# 검색 기준선과 희소 검색 비교

임베딩·리랭커 같은 검색 방법을 같은 조건에서 비교하기 위한 기준선입니다.
문서 10,000건을 청크 44,561개로 나누고, 답이 있는 90문항으로 검색 점수를 측정합니다.

| 파일 | 하는 일 |
|---|---|
| `make_chunks.py` | 문서 추출본을 청크 파일로 만듭니다. |
| `Bm25.java` | 순정 BM25로 문항마다 청크 상위 1,000개를 찾습니다. |
| `score.py` | 검색 결과를 채점합니다. 어떤 검색 방법의 결과든 같은 형식이면 됩니다. |
| `sparse_retrieval.py` | KURE 희소 색인을 만들고 희소 검색과 BM25 결합 결과를 생성합니다. |
| `compare_sparse.py` | 같은 문항의 점수로 유형별 평균과 BM25 대비 짝지은 검정을 계산합니다. |
| `sparse_experiment.toml` | 모델 버전, 검색 조건, 평가 지표를 고정합니다. |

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

## 5. KURE 희소 검색과 BM25 결합

같은 청크 본문과 질문 원문을 문서와 질문에 맞는 방식으로 인코딩합니다. 문서에는 `[D] `, 질문에는 `[Q] `를 붙이고, 특수 토큰을 포함해 최대 8,192토큰을 사용합니다. 벡터의 내적으로 희소 검색 상위 100개를 구합니다. 결합은 BM25와 희소 검색의 상위 100개에 각각 `1 / (60 + 순위)`를 더하는 RRF를 사용합니다. 희소 검색과 RRF에서 점수가 같으면 청크 ID 오름차순으로 정렬합니다. [KURE-Sparse-nano 모델 카드](https://huggingface.co/nlpai-lab/KURE-Sparse-nano)

Linux CPU 16개에서 프로세스 4개와 프로세스당 스레드 4개로 색인합니다. 모델 카드의 풀링과 같은 가중치를 계산하면서 최대 풀링 뒤에 로그 변환을 적용하고, 한 문서의 어휘 점수만 한 번에 메모리에 둡니다. 패딩을 줄이기 위해 토큰 수가 비슷한 청크를 묶습니다. 각 청크는 결과에 한 번씩 들어갑니다.

```bash
uv venv --no-project --python 3.12 data/local/.venv-retrieval
uv pip install --python data/local/.venv-retrieval/bin/python \
  --index pytorch=https://download.pytorch.org/whl/cpu \
  'torch==2.8.0+cpu' 'transformers==5.14.1' 'tokenizers==0.22.2' \
  'huggingface-hub==1.33.0' 'numpy==2.4.6' 'scipy==1.17.1'

root=data/local/bm25
env_dir=data/local/.venv-retrieval/bin
"$env_dir/hf" download nlpai-lab/KURE-Sparse-nano \
  --revision a2ad884bbb6e8d03f3b5f3973548047bdffb27d4 --local-dir "$root/kure-model" \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  1_ShiftedTopKSpladePooling/config.json

export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_DYNAMIC=FALSE TOKENIZERS_PARALLELISM=false

"$env_dir/python" -m retrieval.sparse_retrieval build \
  "$root/chunks_900-1100.jsonl" "$root/kure-model" "$root/sparse_index"
"$env_dir/python" -m retrieval.sparse_retrieval search \
  "$root/queries.tsv" "$root/run_bm25.txt" "$root/kure-model" "$root/sparse_index" "$root"

for method in bm25 sparse rrf; do
  "$env_dir/python" retrieval/score.py \
    "$root/qrels.txt" "$root/run_$method.txt" "$root/scores_$method.csv"
done
"$env_dir/python" -m retrieval.compare_sparse "$root/qrels.txt" "$root/queries.tsv" \
  "$root/run_bm25.txt" "$root/run_sparse.txt" "$root/run_rrf.txt" > "$root/comparison.json"
```

- 색인, 검색 결과, 문항별 점수와 시간은 `data/local/bm25/`에 저장합니다. 색인 명령이 중단되면 같은 설정과 출력 폴더로 다시 실행해 완료된 색인 배치를 이어서 쓸 수 있습니다. `index_measurements.json`의 `resumed_chunks`에서 재사용한 청크 수를 확인합니다.
- `Bm25.java`에 네 번째 인자로 시간 기록 JSON 경로, 다섯 번째 인자로 `100`을 주면 상위 100개를 검색할 때의 색인 시간과 문항별 검색 시간을 측정합니다. 희소 검색은 `search_timings.csv`에서 인코딩, 내적 검색, RRF 시간을 확인합니다.
- 전체 90문항의 평균과 단순·결합·변경 문항별 평균을 비교합니다. 주 지표는 nDCG@10입니다. 같은 문항끼리 짝지은 양측 t검정의 보정 전 p값과 평균 차이의 95% 신뢰구간을 계산합니다.

### 44,561개 청크와 90문항의 결과

| 검색 방식 | nDCG@10 | Recall@5 | Recall@25 |
|---|---:|---:|---:|
| 순정 BM25 | 0.7111 | 0.6811 | 0.8411 |
| KURE 희소 검색 | 0.7515 | 0.7265 | 0.8681 |
| BM25 + KURE (RRF) | **0.7614** | **0.7478** | 0.8648 |

| BM25 대비 | 지표 | 평균 차이 | 95% 신뢰구간 | p값 |
|---|---|---:|---|---:|
| KURE 희소 검색 | nDCG@10 | +0.0405 | −0.0186 ~ +0.0995 | 0.1769 |
| KURE 희소 검색 | Recall@5 | +0.0454 | −0.0135 ~ +0.1043 | 0.1295 |
| KURE 희소 검색 | Recall@25 | +0.0270 | −0.0187 ~ +0.0728 | 0.2435 |
| BM25 + KURE (RRF) | nDCG@10 | +0.0503 | +0.0147 ~ +0.0859 | 0.0062 |
| BM25 + KURE (RRF) | Recall@5 | +0.0667 | +0.0215 ~ +0.1118 | 0.0043 |
| BM25 + KURE (RRF) | Recall@25 | +0.0237 | −0.0068 ~ +0.0542 | 0.1266 |

RRF에서 nDCG@10과 Recall@5의 개선을 확인했습니다. 희소 검색 단독의 nDCG@10과 두 방식의 Recall@25는 BM25와의 차이를 확인하기에 근거가 부족했습니다.

| 문항 유형 | 검색 방식 | nDCG@10 | Recall@5 | Recall@25 |
|---|---|---:|---:|---:|
| 단순 (30) | 순정 BM25 | 0.8527 | 0.8667 | 0.9444 |
| 단순 (30) | KURE 희소 검색 | 0.8811 | 0.9111 | 0.9556 |
| 단순 (30) | BM25 + KURE (RRF) | 0.8993 | 0.9444 | 0.9611 |
| 결합 (30) | 순정 BM25 | 0.7109 | 0.6456 | 0.8394 |
| 결합 (30) | KURE 희소 검색 | 0.6897 | 0.6383 | 0.8206 |
| 결합 (30) | BM25 + KURE (RRF) | 0.7134 | 0.7078 | 0.8272 |
| 변경 (30) | 순정 BM25 | 0.5697 | 0.5311 | 0.7394 |
| 변경 (30) | KURE 희소 검색 | 0.6837 | 0.6300 | 0.8283 |
| 변경 (30) | BM25 + KURE (RRF) | 0.6713 | 0.5911 | 0.8061 |

### CPU 시간과 메모리

| 처리 | 색인 시간 | 질문당 평균 | 질문당 p95 | 최고 RSS |
|---|---:|---:|---:|---:|
| 순정 BM25 (상위 100개) | 5.76초 | 7.65ms | 17.08ms | 0.65GiB |
| KURE 희소 검색 (상위 100개) | 5시간 20분 35초 | 225.74ms | 273.46ms | 색인 5.48GiB, 검색 1.64GiB |
| BM25 + KURE (RRF) | 두 색인 시간의 합 5시간 20분 41초 | 233.60ms | 284.43ms | 희소 검색과 같은 프로세스에서 RRF 실행 |

- 문서 표식과 특수 토큰을 포함한 청크 최대 길이는 644토큰이며, 잘린 청크는 0개입니다. 검색용 희소 색인 파일 크기는 438,658,629바이트입니다.
- 희소 색인 시간은 문서 인코딩과 파일 저장을 포함합니다. 시작부터 완료까지 5시간 35분 56초가 걸렸으며, 표에서는 일시 정지 15분 21초를 제외했습니다. 색인 메모리는 1초마다 표본을 수집해 부모와 하위 프로세스의 RSS 합계 중 최댓값을 사용했습니다.
- 질문당 시간은 초기 모델·색인 로드 이후 90문항의 단건 검색 시간입니다. RRF는 같은 문항의 BM25·희소 검색·RRF 시간을 더한 직렬 추정치이며, RRF 처리 자체는 평균 0.22ms였습니다. 순정 BM25 상위 100개의 순위와 점수는 기준선 상위 100개와 일치합니다.

## 6. 청크를 다시 만들 때

```bash
uv run python retrieval/make_chunks.py <추출본 폴더> <locations 폴더> data/local/bm25/chunks_900-1100.jsonl
```

- 900~1,100자 안에서 1,000자에 가장 가까운 줄 끝에서 자릅니다. 줄 끝이 없으면 문장 끝, 그다음 공백, 모두 없으면 1,000자에서 자릅니다.
- 겹침은 없습니다. 짧은 문서와 문서 끝에 남은 글은 900자보다 짧을 수 있습니다.
- 추출본과 `locations`도 공개 저장소에 없습니다. 비교할 때는 받은 청크 파일을 그대로 씁니다.
