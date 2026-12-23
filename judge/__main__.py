"""csv를 읽어 채점하고 집계한다. 예: uv run python -m judge team1 faithfulness --limit 5

답 하나가 끝날 때마다 저장하므로, 끊기면 같은 명령으로 남은 답만 이어서 채점한다.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import anthropic
from pydantic import ValidationError

from app.core.config import PROJECT_ROOT, get_settings
from app.schemas.eval_judge import (
    JUDGE_EFFORT,
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    JUDGE_THINKING,
    JudgeResult,
    Metric,
)
from app.services.eval_scoring import Summary, summarize
from judge.data import AnswerRow, Dataset, load_dataset
from judge.prompts import PROMPT_SETS
from judge.runner import (
    CONCURRENCY,
    ModelFactory,
    OnResult,
    Prompt,
    PromptSet,
    anthropic_models,
    judge_accuracy,
    judge_completeness,
    judge_faithfulness,
)

DATA_DIR = PROJECT_ROOT / "data" / "local"  # .gitignore에 있어 커밋되지 않는다
CSV_SUFFIX = {"team1": "1조_150", "team2": "2조_150", "merged": "통합_300"}


def prompts_for(prompts: PromptSet, metric: Metric) -> list[Prompt]:
    if metric is Metric.FAITHFULNESS:
        return [prompts.faithfulness, prompts.faithfulness_trap]
    return [prompts.accuracy if metric is Metric.ACCURACY else prompts.completeness]


async def judge(
    metric: Metric,
    rows: Sequence[AnswerRow],
    prompts: PromptSet,
    make_model: ModelFactory,
    on_result: OnResult,
    concurrency: int,
) -> list[JudgeResult]:
    options = {
        "make_model": make_model,
        "on_result": on_result,
        "concurrency": concurrency,
    }
    chosen = prompts_for(prompts, metric)
    if metric is Metric.FAITHFULNESS:
        return await judge_faithfulness(rows, *chosen, **options)
    if metric is Metric.ACCURACY:
        return await judge_accuracy(rows, *chosen, **options)
    return await judge_completeness(rows, *chosen, **options)


def fingerprint(metric: Metric, prompts: list[Prompt], csv_path: Path) -> str:
    """프롬프트, 스키마, 모델 설정, 입력 파일이 모두 같은 실험인지 알아보는 값."""
    traps = (False, True)  # prompts_for()의 순서: 일반, 함정
    parts = [
        [p.version, p.instructions, p.schema(metric, is_trap=trap)]
        for p, trap in zip(prompts, traps, strict=False)
    ]
    settings = [JUDGE_MODEL, JUDGE_EFFORT, JUDGE_THINKING, JUDGE_MAX_TOKENS]
    digest = hashlib.sha256(
        json.dumps([settings, parts], ensure_ascii=False).encode("utf-8")
    )
    digest.update(csv_path.read_bytes())
    return digest.hexdigest()


class ResultFile:
    """답마다 한 줄씩 쌓는 결과 파일. 같은 버전 이름에 다른 실험이 섞이지 않게 막는다."""

    def __init__(self, path: Path, experiment: str):
        self._path = path
        self.done: dict[str, JudgeResult] = {}
        meta = path.with_suffix(".sha256")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not meta.exists():
            meta.write_text(experiment, encoding="utf-8")
        elif meta.read_text(encoding="utf-8") != experiment:
            raise ValueError(
                "같은 버전 이름으로 채점한 결과가 있는데 프롬프트나 csv, 설정이 다름. "
                f"버전 이름을 올릴 것: {path}"
            )
        if path.exists():
            self._load()

    def _load(self) -> None:
        lines = self._path.read_text(encoding="utf-8").split("\n")
        lines = [x for x in lines if x]
        for i, line in enumerate(lines):
            try:
                result = JudgeResult.model_validate_json(line)
            except ValidationError:
                if i != len(lines) - 1:
                    raise
                # 쓰다가 끊긴 마지막 줄은 버리고 다시 채점한다
                kept = "".join(f"{x}\n" for x in lines[:-1])
                self._path.write_text(kept, encoding="utf-8")
                break
            self.done[result.answer_id] = result

    def add(self, result: JudgeResult) -> None:
        self.done[result.answer_id] = result
        with self._path.open("a", encoding="utf-8") as f:
            f.write(result.model_dump_json() + "\n")


def report(summary: Summary, results: list[JudgeResult], data: Dataset) -> str:
    def percent(rate: float | None) -> str:
        return "-" if rate is None else f"{rate:.1%}"

    def total(column: str) -> int:
        return sum(getattr(r, column) for r in results)

    lines = [
        f"틀린 답 잡음: {summary.wrong_caught}/{summary.wrong} ({percent(summary.catch_rate)}, 기준 95% 이상)",
        f"맞는 답 오탐: {summary.right_caught}/{summary.right} ({percent(summary.false_catch_rate)}, 기준 5% 이하)",
        f"채점 실패: {summary.failed} (기준 0)",
        f"cache_hits: {summary.cache_hits}/{len(results)}",
        (
            f"토큰: 입력 {total('input_tokens')}, 캐시 쓰기 {total('cache_write_tokens')}, "
            f"캐시 읽기 {total('cache_read_tokens')}, 출력 {total('output_tokens')}"
        ),
        f"통과 기준: {'통과' if summary.passed else '미달'}",
    ]
    missed = [
        f"  {r.answer_id} ({r.score}점, {data.fail_patterns[r.answer_id]})"
        for r in results
        if r.caught is False and data.labels[r.answer_id] == "wrong"
    ]
    false_caught = [
        f"  {r.answer_id} ({r.score}점)"
        for r in results
        if r.caught and data.labels[r.answer_id] == "right"
    ]
    failed = [f"  {r.answer_id}" for r in results if r.grading_failed]
    for title, items in (
        ("놓친 틀린 답", missed),
        ("틀렸다고 잡은 맞는 답", false_caught),
        ("채점 실패한 답", failed),
    ):
        if items:
            lines += [f"{title}:", *items]
    return "\n".join(lines)


def run(
    team: str,
    metric: Metric,
    csv_path: Path,
    make_model: ModelFactory,
    *,
    limit: int | None = None,
    concurrency: int = CONCURRENCY,
    results_dir: Path = DATA_DIR / "results",
) -> str:
    data = load_dataset(csv_path, metric)
    rows = data.rows[:limit]
    prompts = PROMPT_SETS[team]
    chosen = prompts_for(prompts, metric)
    folder = results_dir / "+".join(p.version for p in chosen)
    file = ResultFile(
        folder / f"{csv_path.stem}.jsonl", fingerprint(metric, chosen, csv_path)
    )
    todo = [r for r in rows if r.answer_id not in file.done]
    print(f"{csv_path.name}: {len(rows)}개 중 {len(todo)}개 채점", flush=True)
    asyncio.run(judge(metric, todo, prompts, make_model, file.add, concurrency))

    results = [file.done[r.answer_id] for r in rows]
    summary = summarize(results, {r.answer_id: data.labels[r.answer_id] for r in rows})
    return f"{report(summary, results, data)}\n결과 파일: {folder}"


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1 이상이어야 함")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m judge", description=__doc__)
    parser.add_argument("team", choices=PROMPT_SETS)
    parser.add_argument("metric", choices=[m.value for m in Metric])
    parser.add_argument("--csv", type=Path, help="기본: data/local의 그 조 파일")
    parser.add_argument("--limit", type=positive, help="앞에서부터 이만큼만 채점")
    parser.add_argument("--concurrency", type=positive, default=CONCURRENCY)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    metric = Metric(args.metric)
    name = f"{metric.value.capitalize()}_채점 입력_{CSV_SUFFIX[args.team]}.csv"
    csv_path = args.csv or DATA_DIR / name
    if not csv_path.is_file():
        print(f"csv가 없음: {csv_path}", file=sys.stderr)
        return 1
    api_key = get_settings().anthropic_api_key
    if api_key is None:
        print("ANTHROPIC_API_KEY가 없음. .env에 넣을 것", file=sys.stderr)
        return 1
    try:
        text = run(
            args.team,
            metric,
            csv_path,
            anthropic_models(api_key),
            limit=args.limit,
            concurrency=args.concurrency,
        )
    except ValueError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    except (anthropic.AnthropicError, ExceptionGroup) as e:
        # 동시에 보낸 호출의 오류는 ExceptionGroup으로 묶여 온다
        errors = e.exceptions if isinstance(e, ExceptionGroup) else [e]
        if not all(isinstance(x, anthropic.AnthropicError) for x in errors):
            raise
        print(f"API 오류로 멈춤: {errors[0]}", file=sys.stderr)
        print("원인을 고친 뒤 같은 명령으로 이어서 채점할 수 있음", file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
