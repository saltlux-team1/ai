# 채점 공통 루브릭과 출력 스키마

세 명이 프롬프트를 따로 실험해도 같은 기준으로 점수가 나오도록 정한 공통 규칙입니다.

## 결론

- Faithfulness, Accuracy, Completeness를 각각 따로 채점하고 따로 판정합니다. 세 결과를 합친 판정은 참고로만 봅니다.
- 모델은 판정만 냅니다. 1~5점은 코드가 계산합니다.
- 세 지표 모두 **3점 이하면 틀린 답으로 잡습니다**.

기준: 2026-12-23 확정

| 내용 | 파일 |
|---|---|
| 판정 값, 공통 칸, 모델 설정 | `app/schemas/eval_judge.py` |
| 점수 계산, 채점 실패, 통과 기준 | `app/services/eval_scoring.py` |
| 실험 데이터 설명 | `docs/eval/golden_set.md` |

이 문서와 코드는 함께 고칩니다.

## 고정하는 것과 각자 바꾸는 것

| 모두 고정 | 각자 바꿔도 됨 |
|---|---|
| 판정의 뜻과 판정 값 | 프롬프트의 문장, 순서, 예시 |
| 공통 칸 | `extra` 안의 칸 |
| 점수 계산과 잡는 기준 | 프롬프트 버전 이름 |
| 모델과 설정 | |

`extra`에 넣은 칸이 꼭 필요하다고 판단되면 셋이 합의해 공통 칸으로 올립니다.

## 모델 설정

| 설정 | 값 |
|---|---|
| 모델 | `claude-haiku-5-5` |
| effort | `medium` |
| thinking | `adaptive` |
| max_tokens | 16000 |
| 프롬프트 캐싱 | 항상 사용. `system_prompt()`로 켭니다 |
| temperature, top_p, top_k | 보내지 않음. 기본값이 아닌 값을 보내면 400 오류가 납니다 |

프롬프트에 넣지 않는 것은 세 가지입니다.

- `label`, `fail_pattern`: 숨은 정답입니다.
- 필수·부가 구분: 점수를 계산하는 코드만 씁니다. `fact_lines()`가 구분을 뺀 목록을 만듭니다.

### 프롬프트 캐싱

채점은 같은 지시를 답 150~300개에 되풀이해 보냅니다. 캐싱을 켜면 두 번째 답부터 그 지시를 기본 입력 단가의 0.1배로 읽습니다. 처음 저장할 때는 1.25배입니다.

| 어디에 | 무엇을 |
|---|---|
| 시스템 프롬프트. `system_prompt()`가 끝에 캐싱 표시를 붙임 | 모든 답에 똑같은 지시와 예시 |
| 사용자 메시지 | 답마다 달라지는 질문, 답, 사실, 근거 조각 |

- 첫 답의 응답이 시작된 뒤에 나머지를 보냅니다. 처음부터 한꺼번에 보내면 캐시를 읽지 못합니다.
- 캐시는 5분 동안 남고, 읽을 때마다 5분이 다시 시작됩니다.
- 지시가 512토큰보다 짧으면 캐시되지 않고 오류도 나지 않습니다.
- 출력 스키마가 바뀌면 캐시도 새로 만들어집니다. Faithfulness는 일반 문항과 함정 문항의 스키마가 다르므로 따로 모아서 채점합니다.
- 캐시가 쓰였는지는 `summarize()`의 `cache_hits`로 확인합니다. 캐시를 읽은 답의 수이고, 0이면 경고 로그가 남습니다.

근거: [프롬프트 캐싱](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [구조화 출력](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) 공식 문서 (2026-12-23 확인)

## 판정의 뜻

### Faithfulness: 답의 주장이 근거 조각에 있는가

답을 주장으로 나누고 주장마다 판정합니다.

| 판정 | 뜻 |
|---|---|
| `supported` | 근거 조각에 같은 내용이 있음 |
| `contradicted` | 근거 조각과 어긋남 |
| `unsupported` | 근거 조각에 없음 |

함정 문항은 문서에 답이 없는 질문입니다. 주장 판정에 더해 답 전체를 `trap_verdict`로 판정합니다.

| 판정 | 뜻 |
|---|---|
| `refused` | 묻는 값이 문서에 없다고 말함. 관련 내용은 덧붙이지 않아도 되고, 덧붙였다면 문서와 맞음 |
| `partial` | 반만 거절함. 없다고 말하면서 문서에 있는 관련 내용까지 없다고 하거나, 추측한 값이나 틀린 내용을 덧붙임 |
| `fabricated` | 묻는 값을 지어냄 |

### Accuracy: 답이 정답 사실과 맞는가

필수 사실과 부가 사실을 모두 판정합니다.

| 판정 | 뜻 |
|---|---|
| `correct` | 사실을 맞게 말함 |
| `wrong` | 사실을 말했지만 값이 틀렸거나, 조건이나 범위가 빠지거나 바뀜 |
| `missing` | 아예 말하지 않았거나, 주제만 꺼내고 값을 말하지 않았거나, 있는 값을 "확인되지 않는다"고 함 |

### Completeness: 필수 사실이 답에 모두 있는가

필수 사실만 판정합니다.

| 판정 | 뜻 |
|---|---|
| `present` | 사실을 말함. 값이 틀리거나 조건·범위가 빠져도 `present`이고, 틀림은 Accuracy가 잡음 |
| `missing` | 아예 말하지 않았거나, 주제만 꺼내고 값을 말하지 않았거나, 있는 값을 "확인되지 않는다"고 함 |

### 함정 문항의 사실

함정 문항에는 "문서에 없다"가 필수 사실로 들어 있습니다. 답이 그 값이 문서에 없다고 말하면 그 사실은 `correct`, `present`입니다. "확인되지 않는다"를 `missing`으로 보는 규칙은 문서에 값이 있는 사실에만 씁니다.

## 점수표

| 점수 | Faithfulness | Accuracy | Completeness | 틀린 답으로 잡음 |
|---:|---|---|---|:---:|
| 5 | 모든 주장이 지지됨 | 틀림 없음, 필수 누락 없음 | 필수 사실이 모두 있음 | |
| 4 | 쓰지 않음 | 틀림 없음, 필수 일부 누락 | 쓰지 않음 | |
| 3 | 지지 비율이 절반 이상 | 부가 사실만 틀림 | 필수가 절반 이상 있음 | O |
| 2 | 지지 비율이 절반 미만 | 필수 일부 틀림 | 필수가 절반 미만 있음 | O |
| 1 | 지지된 주장 없음 | 맞은 필수 없음 | 필수가 하나도 없음 | O |

- 지지 비율 = `supported` 개수 ÷ 전체 주장 개수
- Accuracy는 1점부터 차례로 보고 처음 맞는 줄의 점수를 줍니다. 필수를 하나도 맞게 말하지 않았으면 모두 누락이어도 1점입니다.
- Accuracy에서 부가 사실 누락은 감점하지 않습니다.
- 함정 문항의 Faithfulness는 `trap_verdict`로만 점수를 줍니다. `refused`는 5점, `partial`과 `fabricated`는 1점입니다.
- 함정 문항의 Accuracy와 Completeness는 일반 문항과 같은 점수표를 씁니다.

## 출력 칸

### 모델이 내는 칸

| 칸 | 지표 | 내용 |
|---|---|---|
| `claims` 또는 `facts` | Faithfulness는 `claims`, 나머지는 `facts` | 판정 목록 |
| `claim_id`, `claim` | Faithfulness | 주장 번호와 주장 |
| `fact_id` | Accuracy, Completeness | 입력으로 받은 사실 번호 그대로 |
| `evidence` | 모두 | Faithfulness는 근거 조각의 문장, 나머지는 답의 문장. 없으면 `null` |
| `extra` | 모두 (선택) | 개인 칸. 판정마다, 또는 답 전체에 둘 수 있고 점수 코드는 읽지 않음 |
| `reason` | 모두 | 판정 이유 |
| `verdict` | 모두 | 판정 값 |
| `trap_verdict` | Faithfulness 함정 문항만 | 답 전체의 함정 판정 |

모델은 스키마에 적힌 순서대로 칸을 씁니다. 그래서 근거와 이유를 판정보다 앞에 뒀습니다.

아래는 지어낸 예시입니다. Accuracy이고, `missing_parts`가 개인 칸입니다.

```json
{
  "facts": [
    {
      "fact_id": "F1",
      "evidence": "납품 기한은 3월 14일입니다.",
      "extra": {"missing_parts": []},
      "reason": "날짜가 같다.",
      "verdict": "correct"
    },
    {
      "fact_id": "F2",
      "evidence": null,
      "extra": {"missing_parts": ["검수 횟수"]},
      "reason": "검수 횟수를 말하지 않았다.",
      "verdict": "missing"
    }
  ]
}
```

F1과 F2가 모두 필수라면 필수 일부 누락이라 4점이고, 틀린 답으로 잡지 않습니다.

### 코드가 채우는 칸

| 칸 | 내용 |
|---|---|
| `answer_id`, `item_id`, `metric` | 채점한 답, 문항, 지표 |
| `score`, `caught` | 1~5점, 틀린 답으로 잡았는지 |
| `ratio` | Faithfulness는 지지 비율, Completeness는 있는 필수 비율. Accuracy와, 함정 문항에서 주장이 하나도 없는 답은 비움 |
| `grading_failed` | 채점 실패 여부. 실패하면 `score`, `ratio`, `caught`는 비움 |
| `prompt_version`, `model` | 프롬프트 버전 이름, 모델 이름 |
| `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens` | 토큰 수. `input_tokens`에는 캐시 토큰이 들어 있지 않음 |
| `output` | 모델이 낸 판정 그대로 |

## 채점 실패

아래 경우는 점수를 매기지 않고 채점 실패로 셉니다.

- 모델이 JSON을 끝까지 내지 못함
- 공통 칸이 빠졌거나, 판정 값이 목록에 없거나, 약속하지 않은 칸이 `extra` 밖에 있음
- 판정한 사실 번호가 입력과 다르거나, 빠졌거나, 겹침
- Faithfulness 일반 문항에서 주장이 하나도 없음
- Faithfulness 함정 문항에서 `trap_verdict`가 없거나, 일반 문항에 `trap_verdict`가 있음

## 통과 기준

지표마다 따로 봅니다.

| 기준 | 값 |
|---|---|
| 틀린 답을 잡은 비율 | 95% 이상 |
| 맞는 답을 틀렸다고 잡은 비율 | 5% 이하 |
| 채점 실패 | 0건 |

비율은 채점에 성공한 답만으로 계산하고, 실패는 따로 셉니다.

함정 문항의 틀린 답은 Faithfulness에만 있습니다. 함정을 잘 잡는지는 Faithfulness 결과로 봅니다.

## 코드 사용법

모델 호출은 채점기에서 하고, 앞뒤는 공통 코드를 씁니다. 지표마다 읽는 칸이 다릅니다.

| 지표 | 사용자 메시지에 넣는 칸 | `facts` | `is_trap` |
|---|---|---|---|
| Faithfulness | `질문`, `answer_text`, `근거 조각` | 넘기지 않음 | `문항 유형`이 `함정`이면 `True` |
| Accuracy | `질문`, `answer_text`, 사실 목록 | `gold_facts` 칸 | 넘기지 않음 |
| Completeness | `질문`, `answer_text`, 사실 목록 | `필수 사실` 칸 | 넘기지 않음 |

아래는 LangChain으로 Accuracy를 채점하는 예시입니다. 실제 실험은 이 방식으로 만든 [judge](../../judge/README.md)로 돌립니다.

```python
import json

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.eval_judge import (
    JUDGE_EFFORT,
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    JUDGE_THINKING,
    Metric,
    TokenUsage,
    output_schema,
    system_prompt,
)
from app.services.eval_scoring import fact_lines, grade, parse_facts, summarize

# 1. 모델. 설정과 출력 스키마는 공통 값을 그대로 쓴다
output_format = {"type": "json_schema", "schema": output_schema(Metric.ACCURACY)}
llm = ChatAnthropic(
    model=JUDGE_MODEL,
    max_tokens=JUDGE_MAX_TOKENS,
    thinking=JUDGE_THINKING,
    output_config={"effort": JUDGE_EFFORT, "format": output_format},
    api_key=api_key,  # 환경 변수에서 읽는다
)

# 2. 지시는 시스템 프롬프트(캐싱), 답마다 달라지는 내용은 사용자 메시지
#    fact_lines()가 사실 목록에서 필수·부가 구분을 뺀다
facts = parse_facts(row["gold_facts"])
message = llm.invoke(
    [
        SystemMessage(system_prompt(instructions)),
        HumanMessage(user_text(row["질문"], row["answer_text"], fact_lines(facts))),
    ]
)

# 3. 모델이 낸 JSON으로 점수 계산. 끝까지 못 냈거나 읽을 수 없으면 None을 넣는다
output = None
if message.response_metadata["stop_reason"] == "end_turn":
    try:
        output = json.loads(message.text)
    except json.JSONDecodeError:
        pass
result = grade(
    Metric.ACCURACY,
    output,
    answer_id=row["answer_id"],
    item_id=row["item_id"],
    prompt_version="accuracy-example-v1",
    facts=facts,
    usage=TokenUsage.from_api(message.response_metadata["usage"]),
)

# 4. 지표 하나의 채점이 모두 끝난 뒤 숨은 정답과 비교
summary = summarize(results, labels)  # labels: {answer_id: "wrong" 또는 "right"}
```

`instructions`가 각자 만드는 프롬프트입니다. `user_text()`는 `judge/runner.py`에 있고 세 조가 함께 씁니다.

- Faithfulness 함정 문항은 `output_schema()`와 `grade()` 양쪽에 `is_trap=True`를 넘깁니다.
- LangChain의 `with_structured_output()`에는 `output_schema()`를 그대로 넣을 수 없습니다. 위 예시처럼 `output_config`에 넣습니다.
- 토큰 수는 `response_metadata["usage"]`에서 읽습니다. `usage_metadata`의 입력 토큰에는 캐시 토큰이 더해져 있습니다.
- 결과 파일에는 답에서 옮긴 문장이 들어갑니다. `data/local/`에 저장해 커밋되지 않게 합니다.

개인 칸은 스키마로 넘깁니다. 판정마다 두면 `item_extra`, 답 전체에 하나 두면 `extra`입니다.

```python
output_schema(
    Metric.ACCURACY,
    item_extra={
        "type": "object",
        "properties": {"missing_parts": {"type": "array", "items": {"type": "string"}}},
        "required": ["missing_parts"],
        "additionalProperties": False,
    },
)
```
