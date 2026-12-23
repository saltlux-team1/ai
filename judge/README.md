# LangChain 채점기 사용법

골든셋으로 Faithfulness, Accuracy, Completeness 채점 프롬프트를 실험하는 도구입니다.
모델(`claude-haiku-5-5`)은 판정만 내고, 1~5점과 통과 여부는 공통 코드가 계산합니다.

- 판정의 뜻과 점수표: [judge_rubric.md](../docs/eval/judge_rubric.md)
- 데이터 설명: [golden_set.md](../docs/eval/golden_set.md)

아래 명령은 모두 저장소 맨 위 폴더(`pyproject.toml`이 있는 곳)에서 실행합니다.

## 1. 준비

1. 라이브러리를 설치합니다.

   ```bash
   uv sync
   ```

2. `.env.example`을 `.env`로 복사하고 `ANTHROPIC_API_KEY`를 채웁니다. `.env`는 커밋하지 않습니다.
3. 팀 드라이브의 채점 입력 csv를 파일 이름 그대로 `data/local/`에 둡니다. 이 폴더도 커밋되지 않습니다.

   | 조 | 파일 |
   |---|---|
   | `team1` | `{지표}_채점 입력_1조_150.csv` |
   | `team2` | `{지표}_채점 입력_2조_150.csv` |
   | `merged` | `{지표}_채점 입력_통합_300.csv` |

   `{지표}`는 `Faithfulness`, `Accuracy`, `Completeness`입니다.

## 2. 실행

먼저 5개로 시험하고, 문제가 없으면 전체를 돌립니다. 시험한 5개는 다시 채점하지 않습니다.

```bash
uv run python -m judge team1 faithfulness --limit 5
uv run python -m judge team1 faithfulness
```

형식은 `python -m judge {조} {지표} [옵션]`입니다.

| 인자 | 값 |
|---|---|
| 조 | `team1`(1조), `team2`(2조), `merged`(통합) |
| 지표 | `faithfulness`, `accuracy`, `completeness` |
| `--limit 5` | 앞에서부터 5개만 채점 |
| `--csv 경로` | 기본 파일 대신 다른 csv를 채점 |
| `--concurrency 3` | 동시에 보내는 수. 기본 5 |

`uv` 명령이 없으면 `uv run python` 대신 `.venv\Scripts\python`(Windows)을 씁니다.

## 3. 결과 보기

화면에 나오는 값은 다음과 같습니다.

| 값 | 뜻 | 통과 기준 |
|---|---|---|
| 틀린 답 잡음 | 틀린 답 가운데 3점 이하를 준 비율 | 95% 이상 |
| 맞는 답 오탐 | 맞는 답 가운데 3점 이하를 준 비율 | 5% 이하 |
| 채점 실패 | JSON이 깨졌거나 끝나지 않았거나 형식이 틀린 답 | 0건 |
| `cache_hits` | 캐시를 읽은 답의 수 | 0이면 캐싱이 안 된 것 |

그 아래에 놓친 틀린 답, 잘못 잡은 맞는 답, 채점에 실패한 답의 `answer_id`가 나옵니다. 프롬프트를 고칠 때 이 답부터 봅니다.

답마다의 판정과 이유는 `data/local/results/{버전 이름}/{csv 이름}.jsonl`에 한 줄씩 저장됩니다.
Faithfulness는 폴더 이름이 `{일반 버전}+{함정 버전}`입니다.

- 중간에 끊기면 같은 명령을 다시 실행합니다. 남은 답만 이어서 채점합니다.
- 채점에 실패한 답도 저장되고, 다시 부르지 않습니다. 프롬프트를 고쳐 새 버전으로 돌립니다.

## 4. 프롬프트 교체하기

### 어느 파일을 고치나

| 파일 | 고치는 사람 |
|---|---|
| [judge/prompts/team1.py](prompts/team1.py) | 1조 |
| [judge/prompts/team2.py](prompts/team2.py) | 2조 |
| [judge/prompts/merged.py](prompts/merged.py) | 통합. 팀 공유본의 예시 프롬프트에서 출발 |
| [judge/prompts/starter.py](prompts/starter.py) | 고치지 않음. 1조와 2조가 함께 출발한 v0이고 비교 기준 |

### 교체 순서

1. 자기 조 파일에 새 프롬프트를 쓰고, 바꿀 칸만 `replace()`로 갈아 끼웁니다.
2. `version`을 새 이름으로 올립니다. 예: `accuracy-team1-v0` → `accuracy-team1-v1`
3. `--limit 5`로 시험한 뒤 전체를 돌립니다.

`judge/prompts/team1.py`에서 Accuracy만 바꾸는 예시입니다. 나머지 지표는 v0을 그대로 씁니다.

```python
from dataclasses import replace

from judge.prompts.starter import starter_prompts

_BASE = starter_prompts("team1")

MY_ACCURACY = """당신은 업무 인수인계 질의응답의 채점자입니다.
...여기에 새 프롬프트를 씁니다...
"""

PROMPTS = replace(
    _BASE,
    accuracy=replace(
        _BASE.accuracy,
        version="accuracy-team1-v1",
        instructions=MY_ACCURACY,
    ),
)
```

v0에 문장이나 예시만 덧붙이려면 `ACCURACY`를 가져와 이어 씁니다.

```python
from dataclasses import replace

from judge.prompts.starter import ACCURACY, starter_prompts

_BASE = starter_prompts("team1")

PROMPTS = replace(
    _BASE,
    accuracy=replace(
        _BASE.accuracy,
        version="accuracy-team1-v2",
        instructions=ACCURACY + "\n## 예시\n...",
    ),
)
```

이전 버전으로 돌아가려면 내용과 버전 이름을 함께 되돌립니다. 저장된 결과가 있으면 다시 채점하지 않고 집계만 보여 줍니다.

### 바꿀 수 있는 칸

| 칸 | 쓰는 곳 | v0 원문 이름 |
|---|---|---|
| `faithfulness` | Faithfulness 일반 문항 | `FAITHFULNESS` |
| `faithfulness_trap` | Faithfulness 함정 문항 | `FAITHFULNESS_TRAP` |
| `accuracy` | Accuracy | `ACCURACY` |
| `completeness` | Completeness | `COMPLETENESS` |

### 프롬프트에 쓸 것

프롬프트(`instructions`)는 시스템 프롬프트로 들어가고, 아래 내용은 코드가 답마다 사용자 메시지로 보냅니다.
프롬프트에서는 이 이름으로 가리키면 됩니다.

| 지표 | 사용자 메시지 |
|---|---|
| Faithfulness | `<질문>`, `<근거_조각>`, `<답>` |
| Accuracy, Completeness | `<질문>`, `<사실_목록>`, `<답>` |

`<사실_목록>`은 `F1 | 검수는 2회`처럼 한 줄에 사실 하나입니다.

판정 값의 이름과 뜻은 루브릭대로 씁니다. 문장, 순서, 예시는 자유롭게 바꿉니다.

| 지표 | 판정 값 |
|---|---|
| Faithfulness | `supported`, `contradicted`, `unsupported` |
| Faithfulness 함정 문항의 `trap_verdict` | `refused`, `partial`, `fabricated` |
| Accuracy | `correct`, `wrong`, `missing` |
| Completeness | `present`, `missing` |

### 프롬프트에 쓰지 않을 것

- 특정 문항의 질문이나 답. 모든 답에 똑같은 지시만 넣어야 캐시를 읽습니다.
- `label`, `fail_pattern`의 값과 필수·부가 구분. 숨은 정답이거나 점수 코드만 쓰는 값입니다.
- 1~5점을 매기라는 지시. 점수는 코드가 계산합니다.

프롬프트가 512토큰보다 짧으면 오류 없이 캐싱만 안 됩니다.

### 개인 칸(`extra`) 바꾸기

모델에게 판정 말고 더 받고 싶은 값이 있으면 개인 칸을 씁니다. 점수에는 영향을 주지 않습니다.

| 인자 | 붙는 곳 | v0에 있는 것 |
|---|---|---|
| `item_extra` | 주장·사실마다 | Accuracy, Completeness의 `missing_parts` |
| `extra` | 답 전체에 하나 | Accuracy의 `extra_claims` |

`replace()` 안에 JSON 스키마를 넣습니다. 빼려면 `None`을 넣습니다.

```python
PROMPTS = replace(
    _BASE,
    accuracy=replace(
        _BASE.accuracy,
        version="accuracy-team1-v3",
        instructions=MY_ACCURACY,
        item_extra={
            "type": "object",
            "properties": {
                "missing_parts": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["missing_parts"],
            "additionalProperties": False,
        },
        extra=None,
    ),
)
```

개인 칸을 바꾸면 그 칸을 어떻게 채울지 적은 프롬프트의 설명도 함께 고칩니다.

## 5. 문제가 생기면

| 메시지 | 할 일 |
|---|---|
| `csv가 없음` | 표시된 경로에 파일이 있는지, 이름이 같은지 확인 |
| `ANTHROPIC_API_KEY가 없음` | 저장소 맨 위 폴더의 `.env`에 키를 넣음 |
| `버전 이름을 올릴 것` | 프롬프트, 개인 칸, csv, 모델 설정 중 하나가 바뀜. `version`을 새 이름으로 바꿈 |
| `캐시에서 읽은 토큰이 없음` | 프롬프트가 512토큰보다 짧은지 확인. Faithfulness를 `--limit`으로 조금만 돌리면 정상이어도 나올 수 있음 |
| `API 오류로 멈춤` | 원인을 고친 뒤 같은 명령을 다시 실행. 끝난 답은 남아 있음 |
| `형식 오류`, `판정한 사실 …이 입력과 다름` | 프롬프트의 판정 값, 개인 칸 설명, 사실 번호 규칙이 스키마와 맞는지 확인 |

## 코드 구조

| 파일 | 역할 |
|---|---|
| `judge/__main__.py` | 명령 실행, 결과 저장, 집계 출력 |
| `judge/runner.py` | 모델 호출과 지표별 함수 세 개 |
| `judge/data.py` | csv 읽기, 숨은 정답 분리 |
| `judge/prompts/` | 조별 프롬프트 |

공통 스키마는 `app/schemas/eval_judge.py`, 점수 계산은 `app/services/eval_scoring.py`를 그대로 씁니다.

코드를 고친 뒤에는 `uv run python -m pytest -q tests/test_judge.py`로 확인합니다. API 키 없이 돌아갑니다.
