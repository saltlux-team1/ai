# 나갈게 AI 서버

FastAPI + LangGraph로 만드는 AI 서버입니다. Spring 백엔드가 내부 API(`/internal/v1/*`)로 호출합니다.

## 시작하기

[uv](https://docs.astral.sh/uv/)가 필요합니다. Python 3.14는 uv가 알아서 설치합니다.

```bash
# 1. 라이브러리 설치 (pyproject.toml, uv.lock 기준으로 모두 같은 버전이 설치됨)
uv sync

# 2. 환경 변수 파일 만들기 → .env를 열어 OPENAI_API_KEY 등 값 채우기
cp .env.example .env

# 3. 서버 실행 (http://localhost:8000/docs)
uv run fastapi dev app/main.py
```

라이브러리를 새로 추가할 때는 `uv add <패키지>`를 쓰고, 바뀐 `pyproject.toml`과 `uv.lock`을 함께 커밋합니다.

## 폴더 구조

```text
app/
├── main.py
├── core/          # 설정, 공통 오류, 인증
├── api/
│   └── routes/    # 내부 API 엔드포인트
├── schemas/       # 요청·응답 DTO
├── services/      # 엔드포인트와 그래프 사이 처리
├── shared/        # 여러 에이전트가 같이 쓰는 모듈 (LLM, 임베딩 등)
├── agents/        # 그래프가 있는 에이전트
│   ├── alphabot/  # 알파봇 (인수인계서 작성)
│   └── betabot/   # 베타봇 (IAPI-007)
└── llm_tasks/     # 그래프 없이 LLM을 부르는 작업
    ├── eval_grading/      # 평가 채점 (IAPI-009)
    ├── graph_extraction/  # 그래프 추출 (IAPI-002)
    └── latest_grouping/   # 최신본 그룹 나누기 (IAPI-003)
docs/
└── eval/          # 채점기 실험용 골든셋 설명
judge/             # 채점기 프롬프트 실험 (judge/README.md)
tests/
data/
```
