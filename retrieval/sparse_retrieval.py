"""Build and query the offline sparse index, and fuse it with a BM25 run."""

import argparse
import csv
import hashlib
import heapq
import json
import multiprocessing
import os
import resource
import tomllib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from scipy.sparse import load_npz, save_npz, vstack

from retrieval.score import read_run

CONFIG = Path(__file__).with_name("sparse_experiment.toml")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, contents):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_sparse(path, matrix):
    temporary = path.with_suffix(".tmp.npz")
    save_npz(temporary, matrix, compressed=False)
    temporary.replace(path)


def peak_rss_kib():
    # Linux ru_maxrss is in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def top_sparse(query, postings, chunk_ids, depth):
    scores = (query @ postings).tocsr()
    matches = (
        (chunk_ids[column], float(score))
        for column, score in zip(scores.indices, scores.data, strict=True)
        if score > 0
    )
    return heapq.nsmallest(depth, matches, key=lambda hit: (-hit[1], hit[0]))


def rrf(rankings, *, k, depth):
    """Fuse ranked candidate lists with one contribution per rank and retriever."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking[:depth], start=1):
            scores[chunk_id] += 1 / (k + rank)
    return heapq.nsmallest(depth, scores.items(), key=lambda hit: (-hit[1], hit[0]))


def read_questions(path):
    with path.open(encoding="utf-8") as stream:
        questions = [line.rstrip("\r\n").split("\t", 1) for line in stream]
    if len(questions) != len({question for question, _ in questions}):
        raise ValueError("질문 파일에 중복된 문항 ID가 있습니다.")
    return questions


def write_run(stream, question_id, hits, name):
    for rank, (chunk_id, score) in enumerate(hits, start=1):
        stream.write(f"{question_id} Q0 {chunk_id} {rank} {score:.12g} {name}\n")


def encode_shards(model_path, model_config, work, cpus):
    from retrieval.kure import KureEncoder

    os.sched_setaffinity(0, cpus)
    encoder = KureEncoder(model_path, model_config)
    batch_size = model_config["batch_size"]
    for path, texts in work:
        batches = [
            encoder.encode(texts[start : start + batch_size], "document")
            for start in range(0, len(texts), batch_size)
        ]
        write_sparse(path, vstack(batches, format="csr"))
        print(f"색인 묶음 {int(path.stem):,}부터 {len(texts):,}개 완료", flush=True)
    return peak_rss_kib()


def validate_model(model_path, config):
    for filename, expected in config["file_sha256"].items():
        if sha256(model_path / filename) != expected:
            raise ValueError(f"모델 파일이 고정한 스냅숏과 다릅니다. {filename}")


def build(args, config):
    from retrieval.kure import document_lengths

    started = perf_counter()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    shards_dir = folder / "shards"
    shards_dir.mkdir(exist_ok=True)
    manifest = folder / "input.json"
    inputs = {
        "chunks_sha256": sha256(args.chunks),
        "config_sha256": sha256(args.config),
    }
    if inputs["chunks_sha256"] != config["data"]["chunks_sha256"]:
        raise ValueError("청크 파일의 SHA-256이 실험 설정과 다릅니다.")
    model_config = config["model"]
    validate_model(args.model, model_config)
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != inputs:
        raise ValueError(
            "다른 청크나 설정의 색인이 있습니다. 새 출력 경로를 사용하세요."
        )
    write_json(manifest, inputs)
    if (folder / "index_measurements.json").exists():
        raise FileExistsError(
            "이미 완성된 색인이 있습니다. 검색 명령에서 이 경로를 사용하세요."
        )

    with args.chunks.open(encoding="utf-8") as stream:
        chunks = [json.loads(line) for line in stream]
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(ids) != config["data"]["chunks"] or len(set(ids)) != len(ids):
        raise ValueError("청크 수 또는 고유 청크 ID 수가 실험 설정과 다릅니다.")
    texts = [chunk["text"] for chunk in chunks]
    del chunks
    lengths = document_lengths(args.model, texts, model_config)
    order = sorted(range(len(ids)), key=lengths.__getitem__)
    available_cpus = sorted(os.sched_getaffinity(0))
    threads = model_config["threads"]
    workers = model_config["workers"]
    if len(available_cpus) < workers * threads:
        raise ValueError("실험 설정의 색인 프로세스가 사용할 CPU가 부족합니다.")
    shard_size = model_config["shard_size"]
    shards = []
    partitions = [[] for _ in range(workers)]
    reused = 0
    for start in range(0, len(order), shard_size):
        path = shards_dir / f"{start:08d}.npz"
        shard = order[start : start + shard_size]
        if path.exists():
            reused += len(shard)
        else:
            partitions[(start // shard_size) % workers].append(
                (path, [texts[i] for i in shard])
            )
        shards.append(path)

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        builds = [
            executor.submit(
                encode_shards,
                args.model,
                model_config,
                work,
                available_cpus[i * threads : (i + 1) * threads],
            )
            for i, work in enumerate(partitions)
            if work
        ]
        worker_peaks = [future.result() for future in builds]

    documents = vstack([load_npz(path) for path in shards], format="csr")
    postings = documents.T.tocsr()
    write_sparse(folder / "postings.npz", postings)
    write_json(folder / "chunk_ids.json", [ids[i] for i in order])
    write_json(
        folder / "index_measurements.json",
        {
            "chunks": len(ids),
            "resumed_chunks": reused,
            "max_document_tokens": max(lengths),
            "truncated_chunks": sum(
                length > model_config["max_tokens"] for length in lengths
            ),
            "index_seconds": perf_counter() - started,
            "peak_rss_kib": peak_rss_kib(),
            "encoder_peak_rss_kib": worker_peaks,
            "postings_bytes": (folder / "postings.npz").stat().st_size,
            "nonzero_weights": int(postings.nnz),
        },
    )


def search(args, config):
    from retrieval.kure import KureEncoder

    started = perf_counter()
    if not (args.index / "index_measurements.json").is_file():
        raise ValueError("색인 구축을 먼저 끝내세요.")
    inputs = json.loads((args.index / "input.json").read_text(encoding="utf-8"))
    if inputs["config_sha256"] != sha256(args.config):
        raise ValueError("검색 설정이 색인 구축에 사용한 설정과 다릅니다.")
    validate_model(args.model, config["model"])
    questions = read_questions(args.queries)
    if len(questions) != config["data"]["questions"]:
        raise ValueError("질문 수가 실험 설정과 다릅니다.")
    bm25 = read_run(args.bm25)
    if bm25.keys() - {question for question, _ in questions}:
        raise ValueError("BM25 결과에 질문 파일에 없는 문항 ID가 있습니다.")
    chunk_ids = json.loads((args.index / "chunk_ids.json").read_text(encoding="utf-8"))
    postings = load_npz(args.index / "postings.npz")
    encoder = KureEncoder(args.model, config["model"])
    encoder.encode(["검색"], "query")
    setup_seconds = perf_counter() - started
    depth = config["ranking"]["depth"]
    k = config["ranking"]["rrf_k"]
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / "run_sparse.txt").open("w", encoding="utf-8") as sparse_run,
        (args.output / "run_rrf.txt").open("w", encoding="utf-8") as rrf_run,
        (args.output / "search_timings.csv").open(
            "w", encoding="utf-8", newline=""
        ) as times,
    ):
        writer = csv.writer(times)
        writer.writerow(["question_id", "encode_ms", "sparse_rank_ms", "rrf_ms"])
        for question, text in questions:
            start = perf_counter()
            query = encoder.encode([text], "query")
            encoded = perf_counter()
            hits = top_sparse(query, postings, chunk_ids, depth)
            ranked = perf_counter()
            fused = rrf(
                (bm25.get(question, []), [chunk_id for chunk_id, _ in hits]),
                k=k,
                depth=depth,
            )
            finished = perf_counter()
            write_run(sparse_run, question, hits, "kure_sparse")
            write_run(rrf_run, question, fused, "bm25_kure_rrf")
            writer.writerow(
                [
                    question,
                    1000 * (encoded - start),
                    1000 * (ranked - encoded),
                    1000 * (finished - ranked),
                ]
            )
    write_json(
        args.output / "search_measurements.json",
        {
            "setup_seconds": setup_seconds,
            "peak_rss_kib": peak_rss_kib(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    index_parser = commands.add_parser("build")
    index_parser.add_argument("chunks", type=Path)
    index_parser.add_argument("model", type=Path)
    index_parser.add_argument("output", type=Path)
    index_parser.set_defaults(run=build)
    search_parser = commands.add_parser("search")
    search_parser.add_argument("queries", type=Path)
    search_parser.add_argument("bm25", type=Path)
    search_parser.add_argument("model", type=Path)
    search_parser.add_argument("index", type=Path)
    search_parser.add_argument("output", type=Path)
    search_parser.set_defaults(run=search)
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        args.run(args, tomllib.load(stream))


if __name__ == "__main__":
    main()
