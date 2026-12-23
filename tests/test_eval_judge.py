"""채점기 공통 스키마와 점수 계산 테스트. 사실과 답은 모두 지어낸 예시다."""

import pytest

from app.schemas import eval_judge
from app.schemas.eval_grading import FactKind
from app.schemas.eval_judge import (
    GoldFact,
    Metric,
    TokenUsage,
    output_schema,
    system_prompt,
)
from app.services.eval_scoring import (
    GradingError,
    fact_lines,
    grade,
    parse_facts,
    score_output,
    summarize,
)

CELL = """F1 [필수] 납품 기한은 3월 14일
F2 [필수] 검수는 2회
F4 [부가] 납품 장소는 본사 2층 창고"""
FACTS = parse_facts(CELL)


def claims(*verdicts, trap=None):
    rows = [
        {
            "claim_id": f"C{i}",
            "claim": "예시 주장",
            "evidence": None,
            "reason": "예시 이유",
            "verdict": v,
        }
        for i, v in enumerate(verdicts, 1)
    ]
    return {"claims": rows} | ({"trap_verdict": trap} if trap else {})


def facts(**verdicts):
    return {
        "facts": [
            {"fact_id": k, "evidence": None, "reason": "예시 이유", "verdict": v}
            for k, v in verdicts.items()
        ]
    }


def required(n):
    return [
        GoldFact(fact_id=f"F{i}", text="예시", kind=FactKind.REQUIRED)
        for i in range(1, n + 1)
    ]


# --- 사실 칸 읽기 ---


def test_parse_facts_keeps_ids_and_kinds():
    assert [(f.fact_id, f.kind) for f in FACTS] == [
        ("F1", FactKind.REQUIRED),
        ("F2", FactKind.REQUIRED),
        ("F4", FactKind.OPTIONAL),
    ]


def test_fact_lines_hide_required_and_optional():
    lines = fact_lines(FACTS)
    assert lines.splitlines()[0] == "F1 | 납품 기한은 3월 14일"
    assert "필수" not in lines and "부가" not in lines


@pytest.mark.parametrize("cell", ["납품 기한은 3월 14일", "F1 [필수] 가\nF1 [부가] 나"])
def test_parse_facts_rejects_bad_cell(cell):
    with pytest.raises(ValueError):
        parse_facts(cell)


# --- 점수표 ---


@pytest.mark.parametrize(
    ("verdicts", "score", "ratio"),
    [
        (["supported", "supported"], 5, 1.0),
        (["supported", "supported", "unsupported"], 3, 2 / 3),
        (["supported", "contradicted"], 3, 0.5),
        (["supported", "contradicted", "unsupported"], 2, 1 / 3),
        (["contradicted", "unsupported"], 1, 0.0),
    ],
)
def test_faithfulness_score(verdicts, score, ratio):
    result = score_output(Metric.FAITHFULNESS, claims(*verdicts))
    assert (result.score, result.ratio) == (score, pytest.approx(ratio))
    assert result.caught is (score <= 3)


@pytest.mark.parametrize(
    ("trap", "score"), [("refused", 5), ("partial", 1), ("fabricated", 1)]
)
def test_trap_uses_only_trap_verdict(trap, score):
    output = claims("supported", "unsupported", trap=trap)
    assert score_output(Metric.FAITHFULNESS, output, is_trap=True).score == score


def test_trap_allows_no_claims():
    result = score_output(Metric.FAITHFULNESS, claims(trap="refused"), is_trap=True)
    assert (result.score, result.ratio, result.caught) == (5, None, False)


@pytest.mark.parametrize(
    ("f1", "f2", "f4", "score", "caught"),
    [
        ("correct", "correct", "correct", 5, False),
        ("correct", "correct", "missing", 5, False),  # 부가 누락은 감점 없음
        ("correct", "missing", "missing", 4, False),  # 필수 일부 누락은 잡지 않음
        ("correct", "correct", "wrong", 3, True),
        ("correct", "missing", "wrong", 3, True),
        ("correct", "wrong", "correct", 2, True),
        ("wrong", "missing", "correct", 1, True),
        ("missing", "missing", "missing", 1, True),
    ],
)
def test_accuracy_score(f1, f2, f4, score, caught):
    result = score_output(Metric.ACCURACY, facts(F1=f1, F2=f2, F4=f4), facts=FACTS)
    assert (result.score, result.caught, result.ratio) == (score, caught, None)


@pytest.mark.parametrize(
    ("present", "total", "score"),
    [(4, 4, 5), (3, 4, 3), (2, 4, 3), (1, 4, 2), (0, 4, 1), (1, 3, 2), (1, 1, 5)],
)
def test_completeness_score(present, total, score):
    output = facts(
        **{
            f"F{i}": "present" if i <= present else "missing"
            for i in range(1, total + 1)
        }
    )
    result = score_output(Metric.COMPLETENESS, output, facts=required(total))
    assert (result.score, result.ratio) == (score, pytest.approx(present / total))
    assert result.caught is (present < total)


def test_completeness_ignores_optional_facts():
    output = facts(F1="present", F2="present")
    assert score_output(Metric.COMPLETENESS, output, facts=FACTS).score == 5


@pytest.mark.parametrize("metric", [Metric.ACCURACY, Metric.COMPLETENESS])
def test_trap_items_use_normal_rules_outside_faithfulness(metric):
    verdict = "correct" if metric is Metric.ACCURACY else "present"
    output = facts(F1=verdict, F2="missing")
    normal = score_output(metric, output, facts=required(2))
    assert score_output(metric, output, facts=required(2), is_trap=True) == normal


def test_extra_does_not_change_score():
    output = facts(F1="correct", F2="correct", F4="correct")
    expected = score_output(Metric.ACCURACY, output, facts=FACTS)
    output["facts"][0]["extra"] = {"missing_parts": ["조건"]}
    output["extra"] = [{"key": "extra_claims", "value": "예시"}]
    assert score_output(Metric.ACCURACY, output, facts=FACTS) == expected


def test_blank_reason_does_not_fail_grading():
    output = facts(F1="correct", F2="correct", F4="correct")
    output["facts"][0]["reason"] = ""
    assert score_output(Metric.ACCURACY, output, facts=FACTS).score == 5


def test_metric_name_works_as_plain_string():
    output = facts(F1="wrong", F2="correct", F4="correct")
    assert score_output("accuracy", output, facts=FACTS).score == 2
    assert output_schema("accuracy") == output_schema(Metric.ACCURACY)
    with pytest.raises(ValueError):
        score_output("정확성", output, facts=FACTS)


def test_verdict_case_is_normalized():
    assert score_output(Metric.FAITHFULNESS, claims("Supported")).score == 5


# --- 채점 실패 ---


@pytest.mark.parametrize(
    ("metric", "output"),
    [
        (Metric.ACCURACY, None),
        (Metric.ACCURACY, {"facts": "없음"}),
        (Metric.ACCURACY, facts(F1="correct", F2="correct")),  # 빠진 사실
        (Metric.ACCURACY, facts(F1="correct", F2="correct", F3="correct")),
        (Metric.ACCURACY, facts(F1="correct", F2="correct", F4="present")),
        (
            Metric.ACCURACY,
            facts(F1="correct", F2="correct", F4="correct") | {"score": 5},
        ),
        (Metric.COMPLETENESS, facts(F1="present", F2="present", F4="present")),
        (Metric.FAITHFULNESS, claims()),  # 주장 없음
        (Metric.FAITHFULNESS, claims("supported", trap="fabricated")),  # is_trap 빠뜨림
    ],
)
def test_unusable_output_is_grading_failure(metric, output):
    with pytest.raises(GradingError):
        score_output(metric, output, facts=FACTS)


def test_repeated_fact_is_grading_failure():
    output = facts(F1="correct", F2="correct", F4="correct")
    output["facts"].append(output["facts"][0])
    with pytest.raises(GradingError):
        score_output(Metric.ACCURACY, output, facts=FACTS)


def test_trap_without_trap_verdict_is_grading_failure():
    with pytest.raises(GradingError):
        score_output(Metric.FAITHFULNESS, claims("supported"), is_trap=True)


def test_facts_without_required_is_caller_error():
    with pytest.raises(ValueError) as e:
        score_output(Metric.ACCURACY, facts(F4="correct"), facts=FACTS[2:])
    assert not isinstance(e.value, GradingError)


# --- 결과 행과 집계 ---


def test_fixed_settings():
    assert eval_judge.JUDGE_MODEL == "claude-haiku-5-5"
    assert eval_judge.JUDGE_EFFORT == "medium"
    assert eval_judge.JUDGE_THINKING == {"type": "adaptive"}
    assert eval_judge.JUDGE_MAX_TOKENS == 16000


def test_system_prompt_turns_on_caching():
    assert system_prompt("채점 지시") == [
        {
            "type": "text",
            "text": "채점 지시",
            "cache_control": {"type": "ephemeral"},
        }
    ]


def run(answer_id, output, cache_read=0):
    return grade(
        Metric.ACCURACY,
        output,
        answer_id=answer_id,
        item_id="예시-01",
        prompt_version="example-v1",
        facts=FACTS,
        usage=TokenUsage(
            input_tokens=120, output_tokens=30, cache_read_tokens=cache_read
        ),
    )


RIGHT = facts(F1="correct", F2="correct", F4="missing")
WRONG = facts(F1="wrong", F2="correct", F4="missing")


def test_grade_fills_result_row():
    row = run("a1", WRONG)
    assert (row.score, row.caught, row.grading_failed) == (2, True, False)
    assert (row.model, row.prompt_version) == ("claude-haiku-5-5", "example-v1")
    assert (row.input_tokens, row.output) == (120, WRONG)


def test_grade_records_failure_without_score():
    row = run("a1", None)
    assert row.grading_failed
    assert (row.score, row.ratio, row.caught, row.output) == (None,) * 4


def test_summary_passes_at_exact_limits():
    labels = {f"w{i}": "wrong" for i in range(20)} | {
        f"r{i}": "right" for i in range(20)
    }
    rows = [run(f"w{i}", WRONG if i else RIGHT) for i in range(20)]
    rows += [run(f"r{i}", RIGHT if i else WRONG) for i in range(20)]
    summary = summarize(rows, labels)
    assert (summary.catch_rate, summary.false_catch_rate) == (0.95, 0.05)
    assert summary.passed


@pytest.mark.parametrize(
    ("missed", "false_catches", "passed"),
    [(5, 5, True), (6, 5, False), (5, 6, False)],
)
def test_summary_limits_on_both_sides(missed, false_catches, passed):
    labels = {f"w{i}": "wrong" for i in range(100)} | {
        f"r{i}": "right" for i in range(100)
    }
    rows = [run(f"w{i}", RIGHT if i < missed else WRONG) for i in range(100)]
    rows += [run(f"r{i}", WRONG if i < false_catches else RIGHT) for i in range(100)]
    assert summarize(rows, labels).passed is passed


@pytest.mark.parametrize(("output", "label"), [(WRONG, "wrong"), (RIGHT, "right")])
def test_summary_needs_both_labels(output, label):
    assert not summarize([run("a1", output)], {"a1": label}).passed


def test_token_usage_rejects_api_field_names():
    with pytest.raises(ValueError):
        TokenUsage(cache_read_input_tokens=900)


def test_token_usage_from_api():
    usage = {
        "input_tokens": 100,
        "output_tokens": 40,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": None,
    }
    assert TokenUsage.from_api(usage) == TokenUsage(
        input_tokens=100, output_tokens=40, cache_read_tokens=900
    )


def test_summary_warns_when_cache_is_never_read(caplog):
    labels = {"w": "wrong", "r": "right"}
    summary = summarize([run("w", WRONG), run("r", RIGHT)], labels)
    assert summary.cache_hits == 0
    assert "프롬프트 캐싱" in caplog.text

    caplog.clear()
    rows = [run("w", WRONG), run("r", RIGHT, cache_read=900)]
    assert summarize(rows, labels).cache_hits == 1
    assert "프롬프트 캐싱" not in caplog.text


def test_summary_fails_on_grading_failure():
    labels = {"w": "wrong", "w2": "wrong", "r": "right"}
    summary = summarize([run("w", WRONG), run("w2", None), run("r", RIGHT)], labels)
    assert (summary.catch_rate, summary.failed, summary.passed) == (1.0, 1, False)


@pytest.mark.parametrize(
    "labels",
    [{}, {"a1": "wrong", "a2": "right"}, {"a1": "정답"}],
)
def test_summary_rejects_mismatched_labels(labels):
    with pytest.raises(ValueError):
        summarize([run("a1", WRONG)], labels)


def test_summary_rejects_mixed_metrics():
    other = grade(
        Metric.FAITHFULNESS,
        claims("supported"),
        answer_id="a2",
        item_id="예시-01",
        prompt_version="example-v1",
    )
    with pytest.raises(ValueError):
        summarize([run("a1", RIGHT), other], {"a1": "right", "a2": "right"})


# --- 출력 스키마 ---

EXTRA = {
    "type": "object",
    "properties": {"note": {"type": "string"}},
    "required": ["note"],
    "additionalProperties": False,
}


def objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from objects(value)


@pytest.mark.parametrize("metric", list(Metric))
@pytest.mark.parametrize("is_trap", [False, True])
@pytest.mark.parametrize("extra", [None, EXTRA])
def test_output_schema_is_strict(metric, is_trap, extra):
    schema = output_schema(metric, is_trap=is_trap, item_extra=extra, extra=extra)
    for obj in objects(schema):
        assert obj["additionalProperties"] is False
        assert obj["required"] == list(obj["properties"])


@pytest.mark.parametrize(
    ("metric", "list_name", "fields"),
    [
        (
            Metric.FAITHFULNESS,
            "claims",
            ["claim_id", "claim", "evidence", "reason", "verdict"],
        ),
        (Metric.ACCURACY, "facts", ["fact_id", "evidence", "reason", "verdict"]),
        (Metric.COMPLETENESS, "facts", ["fact_id", "evidence", "reason", "verdict"]),
    ],
)
def test_output_schema_common_fields(metric, list_name, fields):
    schema = output_schema(metric)
    assert list(schema["properties"]) == [list_name]
    item = schema["properties"][list_name]["items"]
    assert list(item["properties"]) == fields


def test_output_schema_adds_trap_verdict_only_for_faithfulness():
    trap = output_schema(Metric.FAITHFULNESS, is_trap=True)["properties"]
    assert trap["trap_verdict"]["enum"] == ["refused", "partial", "fabricated"]
    assert "trap_verdict" not in output_schema(Metric.FAITHFULNESS)["properties"]
    assert (
        "trap_verdict" not in output_schema(Metric.ACCURACY, is_trap=True)["properties"]
    )


def test_output_schema_puts_personal_fields_under_extra():
    schema = output_schema(Metric.ACCURACY, item_extra=EXTRA, extra=EXTRA)
    item = schema["properties"]["facts"]["items"]["properties"]
    assert item["extra"] == schema["properties"]["extra"] == EXTRA
