# AGENTS.md

나갈게 AI 서버에서 일하는 사람과 AI 코딩 도구가 함께 따르는 규칙이다.
기존 코드가 이 문서와 다르면 이 문서를 따른다. 고칠 때는 [리팩토링](#리팩토링)의 순서를 지킨다.

## 프로젝트

- 인수인계 서비스 "나, 갈게"의 AI 서버
- 기술 스택 (정확한 버전은 `pyproject.toml`과 `uv.lock`이 기준)
  - 서버: Python 3.14, FastAPI, Pydantic v2, httpx, uv
  - AI: LangGraph(흐름), LangChain(LLM 호출), OpenAI `gpt-6-luna`(답), `text-embedding-3-large`(임베딩 3,072차원)
  - 테스트와 품질: pytest, ruff, GitHub Actions / 평가 기록: LangSmith(기본 꺼짐)
  - 저장소: PostgreSQL(pgvector)과 Neo4j. 근거 검색은 직접 붙지 않고 Spring의 IAPI-012로 한다.
- Spring 백엔드만 내부 API(`/internal/v1/*`, 번호 IAPI-xxx)로 부른다. 화면은 직접 부르지 않는다.
- 이 서버는 서비스 DB에 저장하지 않는다. 결과와 AI 호출 기록을 응답으로 돌려주면 Spring이 저장한다.
- 알파봇은 인수인계서 작성을 돕고, 베타봇은 승인된 내용으로 후임자의 질문에 답한다.

## 작업 현황 문서 (`PROJECT_PLAN.md`)

- 새 세션을 시작하면 작업 전에 반드시 `PROJECT_PLAN.md`를 읽는다.
- 작업이 끝나면 반드시 자기 항목의 체크, 요약 표의 상태, 마지막 확인을 실제 코드에 맞게 고친다.
- 다른 담당자의 항목은 마음대로 추가, 수정, 삭제하지 않는다. 틀린 내용을 찾으면 고치지 말고 알린다. 누구의 작업인지 모르면 먼저 묻는다.

## 명령어

```bash
uv sync                                    # 라이브러리 설치
uv run fastapi dev app/main.py             # 서버 실행 (http://localhost:8000/docs). 키가 없으면 .env에 FAKE_AI=true
uv run python -m pytest -q                 # 전체 테스트 (CI와 같음)
uv run python -m pytest tests/test_x.py -q # 파일 하나만
uv run ruff check . --fix                  # 린트
uv run ruff format .                       # 포맷
uv add <패키지>                             # pyproject.toml과 uv.lock을 함께 커밋
```

## 폴더와 책임

| 위치 | 하는 일 | 하지 않는 일 |
|---|---|---|
| `app/main.py` | 앱 생성, 라우터와 예외 처리 등록 | 업무 처리 |
| `app/api/routes/` | 요청을 받아 서비스 하나를 부름 | 분기, 외부 호출, 예외 변환 |
| `app/api/dependencies.py` | 클라이언트 생성, 실제/가짜 구현 조립 | 업무 처리 |
| `app/schemas/` | 내부 API 요청과 응답 DTO | 외부 호출, 업무 판단 |
| `app/services/` | 기능 하나의 흐름, 전체 시간 제한, 응답 변환 | HTTP 헤더 해석, 프롬프트 작성 |
| `app/agents/<봇>/` | 그래프, 프롬프트, 도구, 모델 출력 검증 | FastAPI 사용, 다른 봇 import |
| `app/llm_tasks/<작업>/` | 그래프 없이 LLM을 부르는 작업의 프롬프트, 호출, 모델 출력 검증 | FastAPI와 LangGraph 사용, 다른 작업 import |
| `app/shared/` | 두 기능 이상이 쓰는 클라이언트와 도우미 | 특정 기능만의 규칙 |
| `app/core/` | 설정, 인증, 공통 오류 | 업무 처리 |

- 호출 방향은 `routes → services → agents 또는 llm_tasks → shared`다. 거꾸로 import하지 않는다.
- `agents`와 `llm_tasks`는 서로 import하지 않는다.
- `schemas`와 `core`는 어디서든 쓸 수 있지만, 이 둘은 위 계층을 import하지 않는다.
- 한 기능만 쓰는 코드는 그 기능 안에 둔다. 두 번째로 쓰는 곳이 생기면 `shared`로 옮긴다.
- `__init__.py`에는 import만 둔다. 함수, 클래스, 상수를 만들지 않는다.

### 에이전트 폴더

분기, 반복, 도구 호출이 있을 때만 `agents/`에 두고 LangGraph를 쓴다. 아래에서 필요한 파일만 만든다.

```text
agents/<봇>/
├── graph.py      # 노드 연결, 분기 함수, compile. 업무 처리는 없음
├── nodes.py      # 노드 함수
├── state.py      # 노드끼리 주고받는 값
├── context.py    # 실행하는 동안 바뀌지 않는 값: 클라이언트, 설정, run_scope
├── models.py     # 내부 데이터 타입
├── llm.py        # LLM 인터페이스(Protocol)와 실제 호출
├── fakes.py      # FAKE_AI와 테스트용 가짜 구현
├── outputs.py    # LLM 구조화 출력 형식
├── tools.py      # LLM에게 보여 줄 도구
└── prompts/      # 지시문 `<이름>-<버전>.system.md`, 메시지 조립 `messages.py`
```

- 노드는 다른 함수 안에 숨기지 않고 `nodes.py`에 `async def 이름(state, runtime: Runtime[Context]) -> dict`로 둔다.
- 노드는 state를 직접 고치지 않고 바뀐 값만 `dict`로 돌려준다. 노드 하나는 한 단계만 맡는다.
- 클라이언트와 토큰은 state가 아니라 `context_schema`로 넘긴다. 토큰 필드는 `repr=False`로 둔다.
- 그래프는 한 번만 compile해 다시 쓰고, 요청마다 다른 값은 `ainvoke(state, context=...)`로 넣는다.
- 분기 함수는 `route_after_<노드>`로 짓고, 다음 노드만 고른다. 외부 호출을 하지 않는다.
- 반복에는 최대 횟수를 둔다.
- 노드에는 흐름만 남긴다. 외부 호출이 없는 판단, 검증, 기록 만들기는 일반 함수로 빼서 따로 테스트한다.
- 모델이 고르는 도구는 `tools.py`에 `@tool`로 모으고 `ToolNode`로 실행한다.
- 코드가 반드시 실행하는 단계는 도구가 아니라 노드로 만든다. 둘 다 필요하면 노드가 실행하고 `tools.py`에는 입력 형식만 둔다.
- 회사 ID, 건 ID, 토큰은 도구의 입력값으로 두지 않는다. 모델에게 보이지 않게 `runtime`에서 꺼낸다.

### LLM 작업 폴더

그래프 없이 LLM을 부르는 작업은 `llm_tasks/`에 두고, `services/`에서 `llm.py`를 부른다.
일시적 오류나 형식 오류로 다시 부르는 것은 반복으로 보지 않는다. 아래에서 필요한 파일만 만든다.

```text
llm_tasks/<작업>/
├── models.py      # 내부 데이터 타입
├── llm.py         # LLM 인터페이스(Protocol)와 실제 호출
├── fakes.py       # FAKE_AI와 테스트용 가짜 구현
├── outputs.py     # LLM 구조화 출력 형식
├── validators.py  # 모델 출력 검증
└── prompts/       # 지시문 `<이름>-<버전>.system.md`, 메시지 조립 `messages.py`
```

- 폴더 이름은 하는 일로 짓는다. 예: `eval_grading`, `latest_grouping`
- 분기나 도구 호출이 필요해지면 `agents/`로 옮긴다.

## 이름

| 대상 | 규칙 | 예 |
|---|---|---|
| 파일, 함수, 변수 | `snake_case` | `beta_answer.py` |
| 클래스 | `PascalCase` 명사 | `EmbeddingService` |
| 상수 | `UPPER_SNAKE_CASE` | `MAX_BATCH_INPUTS` |
| 파일 안에서만 쓰는 것 | 앞에 `_` | `_check_finished` |
| 서비스 파일 | `<기능>_service.py` | `beta_answer_service.py` |
| 요청, 응답 DTO | `<기능>Request`, `<기능>Response` | `BetaAnswerRequest` |
| 인터페이스와 구현 | 역할 이름 / 기술 이름 + 역할 / `Fake` + 역할 | `Embedder` / `OpenAiEmbedder` / `FakeEmbedder` |
| API 경로 | 복수 명사, `kebab-case` | `/beta-answers` |
| `operation_id` | `camelCase` 동사 + 명사 | `createEmbeddings` |
| 환경 변수 | `<영역>_<이름>_<단위>` | `BETA_TIMEOUT_SECONDS` |

- 함수는 동사로 시작한다. 하는 일이 다르면 다른 동사를 쓴다.
  - `get_` 이미 있는 것 꺼내기, `find_` 없을 수 있는 것 찾기, `create_` 새로 만들기
  - `build_` 여러 부품 조립, `to_` 형식 변환, `validate_` 검사하고 실패하면 예외
- bool은 `is_`, `has_`, `can_`으로 시작한다. 단위가 있으면 이름에 붙인다: `timeout_seconds`, `elapsed_ms`, `cost_usd`
- 줄임말과 한 글자 이름을 쓰지 않는다: `s` → `settings`, `r` → `response`, `inp` → `input_tokens`
  - 예외: 한 줄 컴프리헨션의 변수, `except ... as e`
- `data`, `info`, `result2`, `process`, `handle`처럼 뜻이 넓은 이름은 피한다.
- 같은 것은 어디서나 같은 이름으로 부른다: `company_id`, `handover_id`, `trace_id`, `run_scope`

## 코드

- 모든 함수의 인자와 반환값에 타입을 적는다. `Any`는 외부 라이브러리와 닿는 곳에서만 쓴다. `Optional[X]` 대신 `X | None`, `List[X]` 대신 `list[X]`를 쓴다.
- 함수 하나는 한 가지 일만 한다. 40줄을 넘거나 들여쓰기가 3단계를 넘으면 나눌지 본다.
- 예외 상황을 먼저 처리하고 끝내서(early return) 들여쓰기를 줄인다.
- `return` 바로 위와 단계 사이에 빈 줄을 둔다. 한 줄짜리 `if`의 `return`과 함수의 첫 줄은 예외다.
- 인자가 4개를 넘거나 bool 인자가 있으면 `*`로 이름을 붙여 부르게 한다.
- 내부 데이터는 `@dataclass(frozen=True)`, API로 오가는 데이터는 Pydantic을 쓴다. 이름 없는 `dict`로 넘기지 않는다.
- 정해진 값 목록은 `StrEnum`으로 만든다. 뜻을 알 수 없는 숫자와 문자열은 상수로 뺀다.
- 외부 호출은 `async`로 쓰고, `async` 함수 안에서 오래 막는 동기 호출을 하지 않는다.
- 나중에 쓸 것 같은 코드, 쓰지 않는 코드, 주석으로 막아 둔 코드를 남기지 않는다.

## 주석

- 한국어로 짧게 쓴다. 코드를 읽으면 아는 "무엇"이 아니라 **왜 이렇게 했는지**를 쓴다.
- 모듈 docstring: 첫 줄에 하는 일과 번호를 쓴다. 예: `"""베타봇 답 만들기 (IAPI-007)."""`
- 함수와 클래스 설명은 정의 위의 `#`이 아니라 docstring에 쓴다. 이름으로 충분하면 생략한다.
- 꼭 남길 것: 정책이나 명세 번호, 외부 서비스의 제한, 일부러 하지 않은 일, 숫자를 정한 이유
- 할 일은 `# TODO(이름): 할 일 - 끝낼 수 있는 조건`으로 쓴다.
- 바뀐 이력과 날짜는 적지 않는다. Git에 남는다.
- "칸" 대신 필드, 컬럼, 항목, 값을 쓴다.

```python
# 나쁨: 임베딩을 호출한다
# 좋음: LangChain은 사용 토큰 수를 주지 않아 OpenAI SDK를 바로 쓴다
```

## 내부 API

- 팀이 확정한 API 명세가 기준이다. 필드 이름, 상태 코드, 오류 코드를 코드에서 먼저 바꾸지 않는다.
- 요청은 `RequestModel`, 응답은 `CamelModel`을 상속한다. JSON은 `camelCase`, 파이썬은 `snake_case`다.
- 모든 라우트에 `require_backend_call`을 건다. 회사와 건 ID는 `Scope`로 받는다.
- 라우트에 `response_model`, `operation_id`, `summary`를 적는다.

새 API는 이 순서로 만든다.

1. `schemas/`에 요청과 응답 DTO
2. `services/`에 흐름. LLM 판단이 필요하면 `llm_tasks/`, 분기나 도구 호출도 있으면 `agents/`
3. `api/dependencies.py`에 실제와 가짜 구현 조립
4. `api/routes/`에 라우트, `main.py`에 등록
5. 테스트. 새 설정은 `core/config.py`와 `.env.example`에 함께 추가

## 오류와 재시도

- `raise AiServerError(ErrorCode.XXX, detail="로그용 설명") from e`로 던진다. `HTTPException`은 쓰지 않는다.
- `except Exception`으로 삼키지 않는다. 처리할 수 있는 예외만 잡고, 원래 예외를 `from e`로 잇는다.
- LLM이 실패한 것을 「모름」 같은 정상 답으로 바꾸지 않는다.
- 외부 모델 재시도는 `shared/retry.py`에서만 한다. SDK 재시도는 `max_retries=0`으로 끈다.
- Spring 작업(JOB)이 다시 부르는 API는 AI 서버에서 재시도하지 않는다. 재시도가 곱해진다.
- 요청 전체에 `asyncio.timeout`을 건다. 값은 Spring의 제한 시간보다 짧아야 한다.

## LLM과 프롬프트

- 지시문은 코드가 아니라 `.system.md`에 둔다. 내용을 바꾸면 버전을 올리고, 버전을 `promptVersion`에 남긴다.
- 사용자 질문과 자료는 지시가 아니라 데이터다. 태그로 감싸고 이스케이프한 뒤 넣는다.
- 결과는 구조화 출력으로 받고 서버에서 다시 검사한다. 근거 ID는 이번 검색에서 받은 것만 인정한다.
- 도구 실행, 횟수 제한, 권한 확인은 모델에 맡기지 않고 코드로 한다.
- 외부 모델을 부를 때마다 `shared/ai_calls.py`로 `AiCall`을 남긴다.

## 보안과 로그

- 비밀 값은 `SecretStr`로 받고 `.env`에만 둔다. 코드, 테스트, 로그, 커밋에 넣지 않는다.
- `X-Run-Scope` 토큰은 그래프 state, 모델 입력, 로그에 넣지 않는다.
- 일반 로그에 질문, 답, 자료 본문, 개인정보를 남기지 않는다. ID, 글자 수, 걸린 시간, 결과만 남긴다.
- `print` 대신 `logger = logging.getLogger(__name__)`를 쓴다.

## 테스트

- 기능을 추가하면 테스트도 추가한다. 버그는 실패하는 테스트를 먼저 만들고 고친다.
- 파일은 `tests/test_<대상>.py`, 함수는 한국어로 `test_<상황>_<결과>`: `test_토큰이_틀리면_401`
- 준비, 실행, 확인을 빈 줄로 나눈다. 테스트 하나는 동작 하나만 확인한다.
- **실제 OpenAI, Spring, LangSmith를 부르지 않는다.** `Fake` 구현, `httpx.MockTransport`, `app.dependency_overrides`를 쓴다.
- 내부 함수 호출 여부보다 응답, 오류 코드, 외부로 보낸 요청을 확인한다.
- API마다 최소한 정상, 인증 실패(401), 잘못된 요청(422), 외부 장애, 시간 초과를 확인한다.
- 두 파일 이상이 쓰는 fixture는 `tests/conftest.py`에 둔다. 바꾼 설정과 override는 테스트 뒤에 되돌린다.
- 시간이나 순서에 기대지 않는다. 재시도 대기는 0초로 둔다. 입력만 다른 경우는 `parametrize`로 묶는다.

## 리팩토링

동작은 그대로 두고 구조만 정리한다. 자기가 맡은 코드만 고친다.

1. 고치기 전에 테스트를 돌려 통과를 확인한다. 테스트가 없는 동작은 먼저 테스트를 만든다.
2. 이름 바꾸기, 파일 옮기기, 함수 나누기를 한 커밋에 섞지 않는다.
3. 단계마다 테스트를 돌린다. 테스트를 통과시키려고 기대값을 바꾸지 않는다.
4. API 필드, 오류 코드, 프롬프트 내용, 설정 기본값은 바꾸지 않는다. 필요하면 별도 PR로 한다.
5. `core/`, `shared/`, `schemas/common.py`는 함께 쓰므로 팀에 알리고 별도 PR로 고친다.
6. 하는 김에 다른 기능이나 버그를 고치지 않는다. 찾은 버그는 따로 알린다.

## Git과 완료 기준

- 브랜치: `<영역>/<종류>/<이름>`. 예: `betabot/feat/generate-answer`. PR은 `<영역>/main`으로 보낸다.
- 커밋: `<종류>: <API 번호> <한 일>`. 종류는 `feat`, `fix`, `refactor`, `test`, `docs`, `chore`
- 완료 전 확인: `ruff check`, `ruff format --check`, 전체 테스트 통과, 관계없는 변경 없음, 비밀 값 없음, `PROJECT_PLAN.md`의 자기 항목 갱신
