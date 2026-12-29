# AI 서버 구현 현황

AI 서버(FastAPI)에 필요한 기능이 구현됐는지 담당자별로 확인하는 문서다.

- **마지막 확인:** 2026-12-29 IAPI-002, IAPI-003. 나머지 항목은 2026-12-28 GitHub 브랜치 확인 기준
- **기준:** 팀 API 명세(12/24 판)의 서버 간 API와 담당자
- **주의:** 각자 PC에만 있는 코드는 반영하지 않았다. IAPI-002는 테스트를 실행했고, 나머지 항목은 코드와 테스트가 있는지만 확인했다.

## 고치는 방법

- `[x]`: 코드와 테스트가 GitHub의 `<영역>/main`이나 `develop`에 있음. `[ ]`: 없거나 일부만 됨
- 기능을 끝낸 PR에서 자기 항목을 체크하고, 아래 요약 표와 마지막 확인을 함께 고친다.
- 상태: `시작 전` → `진행 중` → `구현됨`(API는 있고 보완할 항목이 남음) → `완료`(모두 체크됨)
- 막힌 일은 항목 끝에 `(막힘: 이유)`를 붙인다.

## 요약

| API | 기능 | 담당 | 상태 | 코드 위치 | develop 병합 |
|---|---|---|---|---|---|
| IAPI-001 | 임베딩 만들기 | ParkChanwong | 완료 | `material/main` | O |
| IAPI-002 | 그래프 추출 | seyoung-commits | 완료 | `knowledge/main` | O |
| IAPI-003 | 최신본 그룹 나누기 | ParkChanwong | 완료 | `material/main` | X |
| IAPI-004 | AI 초안 쓰기 | suyoungbang | 구현됨 | `alphabot/main` | X |
| IAPI-005 | 보완 질문 만들기 | suyoungbang | 구현됨 | `alphabot/main` | X |
| IAPI-006 | 패키지 지침 파일 쓰기 | kodonghui | 시작 전 | | |
| IAPI-007 | 베타봇 답 만들기 | Kdoby | 구현됨 | `betabot/main` | O |
| IAPI-008 | 문의 내용 미리 채우기 | Kdoby | 시작 전 | | |
| IAPI-009 | 평가 채점 | jisuk-ssi | 구현됨 | `eval/main` | X |
| IAPI-010 | LangSmith 평가 기록 | jisuk-ssi | 완료 | `eval/main` | X |
| IAPI-011 | AI 호출 전문과 LangSmith 기록 삭제 | jisuk-ssi | 구현됨 | `close/main` | X |
| IAPI-012 | 근거 찾기 (Spring이 제공, AI 서버가 호출) | Kdoby | 완료 (호출하는 쪽) | `betabot/main` | O |

AI 서버가 제공하는 API 11개 중 완료 4개, 구현됨 5개, 시작 전 2개

---

## Kdoby

### IAPI-007 베타봇 답 만들기 `POST /internal/v1/beta-answers`

- [x] 요청 검증과 응답 형식 (빈 질문, 1,000자 초과, 명세에 없는 필드 거절)
- [x] 업무 질문인지 판정하고 첫 검색 문장 만들기
- [x] 근거를 찾고, 부족하면 검색 문장을 바꿔 다시 찾기 (최대 2회)
- [x] 답함, 모름, 업무 밖 세 가지로 판정
- [x] 모델이 지어낸 근거 ID 버리기. 근거나 답이 없으면 모름으로 바꾸기
- [x] 서로 다른 값과 그 근거 함께 돌려주기
- [x] 최근 앞 대화 6개까지 반영
- [x] 끊긴 답과 형식이 틀린 답을 오류로 처리
- [x] `aiCalls`, `toolCalls` 기록 돌려주기
- [x] 평가용 검색 근거 목록 `retrievedEvidence` 돌려주기 (순위순, 자료 번호와 글자 위치)
- [x] 전체 9초 제한 (넘으면 504)
- [ ] 리랭커: 지금은 검색 점수 순서를 그대로 씀 (막힘: 제공사 미정)
- [x] 대화 번호를 `X-Run-Scope`의 실행 ID와 같게 만들기 (`run-beta-{건 ID}-{추적 번호}`)
- [ ] 비용 기록: 단가 기본값이 0이고, 질문 임베딩의 토큰 수도 0으로 남음

### IAPI-008 문의 내용 미리 채우기 `POST /internal/v1/inquiry-drafts`

- [ ] 요청과 응답 DTO, 라우트
- [ ] B의 질문과 앞 대화로 문의 내용 만들기
- [ ] 일시적 오류에 총 2회 시도, 전체 시간 제한
- [ ] 테스트

### IAPI-012 근거 찾기 호출 `Spring POST /internal/v1/evidence-searches`

- [x] 요청 보내기와 응답 읽기 (`app/shared/evidence_client.py`)
- [x] Spring 오류를 AI 서버 오류 코드로 변환
- [x] Spring 없이 쓰는 가짜 구현

## ParkChanwong

### IAPI-001 임베딩 만들기 `POST /internal/v1/embeddings`

- [x] 여러 글을 한 번에 임베딩하고 요청 순서대로 돌려주기
- [x] OpenAI 한도에 맞춰 나눠 보내기
- [x] 하나라도 실패하면 전체 실패
- [x] 벡터 길이(3,072)와 개수 확인
- [x] 전체 시간 제한과 비용 기록
- [x] 로그에 글 본문을 남기지 않기

### IAPI-003 최신본 그룹 나누기 `POST /internal/v1/latest-groupings`

- [x] 요청과 응답 DTO, 라우트
- [x] 같은 항목을 가리키는 값끼리 묶기
- [x] 모델 출력 검증, 전체 시간 제한
- [x] 테스트

## seyoung-commits

### IAPI-002 그래프 추출 `POST /internal/v1/graph-extractions`

- [x] 요청과 응답 DTO, 라우트
- [x] 가린 텍스트 조각에서 값, 날짜, 메타데이터, 출처 뽑기
- [x] 요청에 없는 문항, 근거 조각, 값이 나오면 오류로 처리
- [x] 실행 범위의 서명, 만료, 회사, 건, 자료 확인
- [x] AI 호출 기록 돌려주기
- [x] 전체 115초 제한과 시간 초과 응답 검증

## suyoungbang

### IAPI-004 AI 초안 쓰기 `POST /internal/v1/drafts`

- [x] 요청과 응답 DTO, 라우트
- [x] 문항마다 근거를 찾아(IAPI-012, 최대 2회) 초안 쓰기
- [x] 문항을 동시에 처리하고 요청 순서대로 돌려주기
- [x] 근거 ID 확인. 근거가 없으면 빈 답으로 두기
- [x] 모델 출력 형식이 틀리면 한 번 다시 요청
- [x] `aiCalls`, `toolCalls` 기록 돌려주기 (형식이 틀려 다시 요청한 호출 포함)
- [x] 전체 시간 제한 55초 (Spring 60초보다 짧게)
- [x] OpenAI 장애와 시간 초과를 명세 오류 코드로 변환. 재시도는 Spring 작업만 함
- [ ] 비용 기록: 단가 기본값이 0이라 비용이 0으로 남음

### IAPI-005 보완 질문 만들기 `POST /internal/v1/followups`

- [x] 요청과 응답 DTO, 라우트, 모순된 요청 거절
- [x] 빈 필수 항목의 근거를 찾고, 없으면 질문 만들기
- [x] 반려 사유와 관련된 항목을 골라 질문 만들기
- [x] 값이 충돌하는 항목은 결과에서 빼기
- [x] 질문 형식 확인, 틀리면 한 번 다시 요청
- [x] `aiCalls`, `toolCalls` 기록 돌려주기 (형식이 틀려 다시 요청한 호출 포함)
- [x] 전체 시간 제한 55초 (Spring 60초보다 짧게)
- [x] OpenAI 장애와 시간 초과를 명세 오류 코드로 변환. 재시도는 Spring 작업만 함
- [ ] 비용 기록: 단가 기본값이 0이라 비용이 0으로 남음

## kodonghui

### IAPI-006 패키지 지침 파일 쓰기 `POST /internal/v1/package-guides`

- [ ] 요청과 응답 DTO, 라우트
- [ ] 지침 파일 4개 쓰기 (`agent.md`, `role.md`, `reference.md`, `skill.md`)
- [ ] 빠지거나 빈 파일 확인, 전체 시간 제한
- [ ] 테스트

## jisuk-ssi

### IAPI-009 평가 채점 `POST /internal/v1/eval-gradings`

- [x] 요청과 응답 DTO, 라우트
- [x] 필수 사실과 부가 사실별 판정, 1~5점 채점
- [x] 모델 출력 확인, 일시적 오류와 형식 오류 재시도
- [x] AI 호출 기록 돌려주기
- [ ] 전체 시간 제한: 호출 하나의 제한만 있음

### IAPI-010 LangSmith 평가 기록 `POST /internal/v1/eval-records`

- [x] 요청과 응답 DTO, 라우트
- [x] 평가 결과 기록. 같은 실행을 다시 보내도 기록은 하나
- [x] 다른 실행의 기록 ID를 쓰면 거절
- [x] LangSmith 연결 실패와 시간 초과 처리

### IAPI-011 AI 호출 전문과 LangSmith 기록 삭제 `POST /internal/v1/trace-deletions`

- [x] 요청과 응답 DTO, 라우트
- [x] 회사와 건 ID가 모두 맞는 LangSmith 기록만 삭제. 반복해도 안전
- [x] LangSmith 연결 실패와 시간 초과 처리
- [ ] AI 호출 전문 삭제 (막힘: 전문을 저장하는 기능이 아직 없음)

## 공통 (담당 미정)

- [x] 서버 상태 확인 `GET /health`
- [x] 설정 읽기와 `.env.example`
- [x] 오류 코드와 공통 오류 응답
- [x] Spring 서비스 토큰 확인
- [x] 외부 모델 재시도
- [x] AI 호출 기록 형식 (`AiCall`)
- [x] 키 없이 실행하는 가짜 모드 (`FAKE_AI`)
- [x] PR에서 테스트 자동 실행
- [ ] `X-Run-Scope` 서명, 만료, 회사, 건 확인: IAPI-002만 확인하고 나머지는 값이 있는지만 봄
- [ ] LLM 프롬프트와 응답 전문을 호출 로그에 저장 (POL-DATA-11). IAPI-011의 삭제 대상
- [ ] ruff 규칙 설정과 CI 린트 검사
- [ ] 여러 테스트가 쓰는 준비 코드를 `tests/conftest.py`로 모으기
- [ ] `alphabot/main`, `eval/main`, `close/main`을 `develop`에 병합

## B안에서 추가되는 것 (팀 확정 전)

확정되면 담당자를 정하고 위로 옮긴다.

- [ ] IAPI-013 새 자료로 빈 항목 채우기
- [ ] IAPI-014 LangSmith 기록 지우기 (IAPI-011에서 분리)
- [ ] 베타봇 전체 제한 시간을 9초에서 28초로 변경
