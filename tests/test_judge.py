"""채점기(judge/) 테스트. 실제 ChatAnthropic이 로컬 가짜 서버를 부르게 해 보낸 요청까지 확인한다."""

import csv
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import pytest
from pydantic import SecretStr

from app.schemas.eval_judge import JUDGE_MODEL, Metric
from app.services.eval_scoring import fact_lines
from judge.__main__ import CSV_SUFFIX, ResultFile, run
from judge.data import load_dataset
from judge.prompts import PROMPT_SETS
from judge.runner import anthropic_models, user_text

SECRET = "숨은방식"  # fail_pattern 값. 요청에 나오면 안 된다


class FakeClaude:
    """답 글자를 보고 판정하는 가짜 Messages API. 요청과 동시 실행 수를 기록한다."""

    def __init__(self):
        self.requests: list[dict] = []
        self.stop_reason = "end_turn"
        self.text: str | None = None  # 정하면 이 글을 그대로 답한다
        self.fail_from: int | None = None  # 이 번째 요청부터 400
        self.log: list[str] = []  # start, end 순서
        self._lock = threading.Lock()
        self._cached: set[str] = set()

    def reply(self, body: dict) -> tuple[int, dict]:
        with self._lock:
            self.requests.append(body)
            self.log.append("start")
            number = len(self.requests)
            prefix = json.dumps([body["system"], body["output_config"]])
            hit = prefix in self._cached
        time.sleep(0.02)
        with self._lock:
            self._cached.add(prefix)
            self.log.append("end")
        if self.fail_from and number >= self.fail_from:
            error = {"type": "invalid_request_error", "message": "가짜 오류"}
            return 400, {"type": "error", "error": error}
        text = self.text or json.dumps(self._judge(body), ensure_ascii=False)
        return 200, {
            "id": f"msg_{number}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "text", "text": text},
            ],
            "stop_reason": self.stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_read_input_tokens": 900 if hit else 0,
                "cache_creation_input_tokens": 0 if hit else 900,
            },
        }

    @staticmethod
    def _judge(body: dict) -> dict:
        user = body["messages"][0]["content"]
        bad = "틀림" in user.split("<답>")[1]
        properties = body["output_config"]["format"]["schema"]["properties"]
        if "claims" in properties:
            verdict = "unsupported" if bad else "supported"
            claim = {"claim_id": "C1", "claim": "c", "evidence": None}
            output = {"claims": [claim | {"reason": "r", "verdict": verdict}]}
            if "trap_verdict" in properties:
                output["trap_verdict"] = "fabricated" if bad else "refused"
            return output
        item = properties["facts"]["items"]["properties"]
        good, wrong = (
            ("present", "missing")
            if "present" in item["verdict"]["enum"]
            else ("correct", "wrong")
        )
        output = {
            "facts": [
                {
                    "fact_id": fact_id,
                    "evidence": None,
                    "extra": {"missing_parts": []},
                    "reason": "r",
                    "verdict": wrong if bad else good,
                }
                for fact_id in re.findall(r"^(F\d+) \|", user, re.MULTILINE)
            ]
        }
        if "extra" in properties:
            output["extra"] = {"extra_claims": []}
        return output


@pytest.fixture
def claude():
    fake = FakeClaude()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, reply = fake.reply(body)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    fake.models = anthropic_models(
        SecretStr("test"), base_url=f"http://127.0.0.1:{server.server_port}"
    )
    yield fake
    server.shutdown()
    server.server_close()


COLUMNS = {
    Metric.FAITHFULNESS: ("근거 조각", "검수는 2회 한다."),
    Metric.ACCURACY: ("gold_facts", "F1 [필수] 검수는 2회\nF4 [부가] 장소는 본사"),
    Metric.COMPLETENESS: ("필수 사실", "F1 [필수] 검수는 2회\nF3 [필수] 기한은 3월"),
}


@pytest.fixture
def make_csv(tmp_path):
    def make(metric: Metric, count: int = 6, **changes):
        """세 개 중 하나는 맞는 답, 절반은 함정 문항이다."""
        path = tmp_path / f"{metric}.csv"
        column, content = COLUMNS[metric]
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            rows = [
                {
                    "answer_id": f"A{i}",
                    "item_id": f"Q{i // 3}",
                    "문항 유형": "함정" if i % 2 else "단순",
                    "질문": "검수는 몇 번 하나요?",
                    "answer_text": "검수는 2회입니다." if i % 3 == 0 else "틀림",
                    column: content,
                    "label": "right" if i % 3 == 0 else "wrong",
                    "fail_pattern": "" if i % 3 == 0 else SECRET,
                }
                | changes
                for i in range(count)
            ]
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return path

    return make


@pytest.mark.parametrize("metric", Metric)
@pytest.mark.parametrize("team", PROMPT_SETS)
def test_scores_and_summary(claude, make_csv, tmp_path, team, metric):
    text = run(team, metric, make_csv(metric), claude.models, results_dir=tmp_path)
    assert "틀린 답 잡음: 4/4" in text
    assert "맞는 답 오탐: 0/2" in text
    assert "채점 실패: 0" in text
    # Faithfulness는 일반·함정 묶음마다 첫 답이 캐시를 만든다
    hits = 4 if metric is Metric.FAITHFULNESS else 5
    assert f"cache_hits: {hits}/6" in text
    assert "통과 기준: 통과" in text


@pytest.mark.parametrize("metric", Metric)
def test_request(claude, make_csv, tmp_path, metric):
    run("team1", metric, make_csv(metric), claude.models, results_dir=tmp_path)
    for body in claude.requests:
        assert body["model"] == JUDGE_MODEL
        assert body["max_tokens"] == 16000
        assert body["thinking"] == {"type": "adaptive"}
        assert body["output_config"]["effort"] == "medium"
        assert body["output_config"]["format"]["type"] == "json_schema"
        assert not {"temperature", "top_p", "top_k", "tools"} & set(body)
        assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
        sent = json.dumps(body, ensure_ascii=False)
        for hidden in (SECRET, "fail_pattern", "label", "[필수]", "[부가]"):
            assert hidden not in sent
        assert "검수는 몇 번" not in body["system"][0]["text"]


def test_trap_rows_use_trap_prompt(claude, make_csv, tmp_path):
    path = make_csv(Metric.FAITHFULNESS)
    run("team1", Metric.FAITHFULNESS, path, claude.models, results_dir=tmp_path)
    prompts = PROMPT_SETS["team1"]
    traps = [
        "trap_verdict" in b["output_config"]["format"]["schema"]["properties"]
        for b in claude.requests
    ]
    assert traps == [False] * 3 + [True] * 3
    assert claude.requests[0]["system"][0]["text"] == prompts.faithfulness.instructions
    assert (
        claude.requests[-1]["system"][0]["text"]
        == prompts.faithfulness_trap.instructions
    )


def test_first_answer_finishes_before_rest(claude, make_csv, tmp_path):
    path = make_csv(Metric.ACCURACY, 12)
    run("team1", Metric.ACCURACY, path, claude.models, results_dir=tmp_path)
    assert claude.log[:2] == ["start", "end"]
    running = peak = 0
    for event in claude.log:
        running += 1 if event == "start" else -1
        peak = max(peak, running)
    assert 1 < peak <= 5


@pytest.mark.parametrize(
    ("stop_reason", "text"),
    [("max_tokens", None), ("refusal", None), ("end_turn", '{"facts": [')],
)
def test_bad_output_is_failure_without_retry(
    claude, make_csv, tmp_path, stop_reason, text
):
    claude.stop_reason, claude.text = stop_reason, text
    path = make_csv(Metric.ACCURACY, 3)
    report = run("team1", Metric.ACCURACY, path, claude.models, results_dir=tmp_path)
    assert "채점 실패: 3" in report
    assert "통과 기준: 미달" in report
    assert len(claude.requests) == 3


def test_resume_after_api_error(claude, make_csv, tmp_path):
    path = make_csv(Metric.ACCURACY)
    claude.fail_from = 4
    with pytest.raises((anthropic.BadRequestError, ExceptionGroup)):
        run(
            "team1",
            Metric.ACCURACY,
            path,
            claude.models,
            results_dir=tmp_path,
            concurrency=1,
        )
    assert len(claude.requests) == 4
    claude.fail_from = None
    text = run("team1", Metric.ACCURACY, path, claude.models, results_dir=tmp_path)
    assert len(claude.requests) == 7  # 끝난 3개는 다시 부르지 않는다
    assert "통과 기준: 통과" in text


def test_limit_then_full_run(claude, make_csv, tmp_path):
    path = make_csv(Metric.ACCURACY)
    args = ("team1", Metric.ACCURACY, path, claude.models)
    run(*args, limit=2, results_dir=tmp_path)
    assert len(claude.requests) == 2
    run(*args, results_dir=tmp_path)
    assert len(claude.requests) == 6


def test_result_file_guards(claude, make_csv, tmp_path):
    path = make_csv(Metric.ACCURACY)
    run("team1", Metric.ACCURACY, path, claude.models, results_dir=tmp_path)
    file = next(tmp_path.rglob("*.jsonl"))
    experiment = file.with_suffix(".sha256").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="버전 이름을 올릴 것"):
        ResultFile(file, "다른 실험")
    # 쓰다가 끊긴 마지막 줄만 버린다
    file.write_text(file.read_text(encoding="utf-8")[:-20], encoding="utf-8")
    assert len(ResultFile(file, experiment).done) == 5
    assert len(ResultFile(file, experiment).done) == 5


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"문항 유형": "모름"}, "모르는 문항 유형"),
        ({"answer_text": " "}, "비어 있음"),
        ({"answer_id": "A1"}, "겹침"),
        ({"gold_facts": "검수는 2회"}, "사실 형식이 아님"),
    ],
)
def test_bad_csv(make_csv, changes, message):
    with pytest.raises(ValueError, match=message):
        load_dataset(make_csv(Metric.ACCURACY, **changes), Metric.ACCURACY)


def test_wrong_metric_csv(make_csv):
    with pytest.raises(ValueError, match="칸이 없음: 근거 조각"):
        load_dataset(make_csv(Metric.ACCURACY), Metric.FAITHFULNESS)


def test_user_text_has_only_grading_content(make_csv):
    row = load_dataset(make_csv(Metric.ACCURACY), Metric.ACCURACY).rows[0]
    text = user_text(Metric.ACCURACY, row)
    assert fact_lines(row.facts) in text
    assert row.question in text and row.answer in text
    assert row.answer_id not in text


def test_prompt_sets():
    assert PROMPT_SETS.keys() == CSV_SUFFIX.keys()
    prompts = [(k, p) for s in PROMPT_SETS.values() for k, p in vars(s).items()]
    assert len({p.version for _, p in prompts}) == len(prompts)
    for metric, prompt in prompts:
        text = prompt.instructions
        if metric == "completeness":
            # 목록에 필수 사실만 있으므로 "필수 사실"이라고 불러도 구분이 드러나지 않는다
            text = text.replace("필수 사실", "사실")
        for hidden in ("fail_pattern", "label", "필수", "부가"):
            assert hidden not in text
