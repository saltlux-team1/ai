"""문서 추출본을 900~1,100자 청크로 잘라 jsonl 하나로 만든다. 표준 라이브러리만 쓴다.

사용법: python retrieval/make_chunks.py <추출본 폴더> <locations 폴더> <출력 jsonl>

추출본 폴더에는 G01.jsonl ~ G10.jsonl이 있다. 한 줄이 문서 하나이고 칸은 id, format, path, parts다.
parts는 {"loc": 위치, "text": 글} 목록이다. 스캔 PDF는 본문을 locations 폴더의 json에서 읽는다.
"""

import collections
import json
import os
import re
import sys

LO, TARGET, HI = 900, 1000, 1100
CELL = re.compile(r"^([A-Z]{1,3})(\d+)=(.*)$", re.DOTALL)
SENT = re.compile(r"(?<=[.!?])\s|(?<=다)\s")


def col(name):
    n = 0
    for ch in name:
        n = n * 26 + ord(ch) - 64
    return n


def read_documents(src):
    for g in range(1, 11):
        with open(os.path.join(src, f"G{g:02d}.jsonl"), encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def body_parts(o, loc_dir):
    """문서 하나의 본문을 (위치, 글) 목록으로 정리한다. 파일 속성과 제목 칸은 뺀다.

    이메일 제목(subject)은 본문 앞에 둔다.
    """
    f = o["format"]
    if f == "pdf_scan":
        name = o["path"].replace("documents/", "").rsplit(".", 1)[0] + ".json"
        with open(os.path.join(loc_dir, name), encoding="utf-8") as f:
            sections = json.load(f)["sections"]
        pages = collections.OrderedDict()
        for s in sections:
            for b in s["locations"]:
                pages.setdefault(b["loc"].split("#")[0], []).append(
                    b.get("source_text", "") or ""
                )
        return [(k, "\n".join(v)) for k, v in pages.items()]
    if f == "xlsx":  # 셀을 행 단위 "| 값 | 값 |"로 잇는다
        out = []
        for p in o["parts"]:
            if p["loc"] == "props":
                continue
            rows, last = collections.OrderedDict(), None
            for line in p["text"].split("\n"):
                m = CELL.match(line)
                if m:
                    last = (int(m[2]), col(m[1]))
                    rows.setdefault(last[0], {})[last[1]] = m[3]
                elif last:
                    rows[last[0]][last[1]] += "\n" + line
            lines = []
            for cells in rows.values():
                v = [cells[c].replace("\n", " ") for c in sorted(cells)]
                lines.append(v[0] if len(v) == 1 else "| " + " | ".join(v) + " |")
            out.append((p["loc"], "\n".join(lines)))
        return out
    if f == "docx":
        sec = collections.OrderedDict()
        for p in o["parts"]:
            if p["text"].strip():
                sec.setdefault(p["loc"].split(":")[0], []).append(p["text"])
        return [(k, "\n".join(v)) for k, v in sec.items()]
    if f == "eml":
        sub = [p["text"] for p in o["parts"] if p["loc"] == "header:subject"]
        return [
            ("subject", sub[0] if sub else ""),
            (
                "body",
                "\n".join(
                    p["text"]
                    for p in o["parts"]
                    if p["loc"].startswith("body") and p["text"].strip()
                ),
            ),
        ]
    return [
        (p["loc"], p["text"])
        for p in o["parts"]
        if p["loc"] not in ("props", "title") and p["text"].strip()
    ]


def cut(text, lo=LO, target=TARGET, hi=HI):
    """900~1,100자 안에서 1,000자에 가장 가까운 줄 끝에서 자른다. 겹침은 없다.

    줄 끝이 없으면 문장 끝, 그다음 공백, 모두 없으면 1,000자에서 자른다.
    남은 글이 1,100자 이하면 그대로 한 청크로 둔다.
    """
    out, i, n = [], 0, len(text)
    while n - i > hi:
        w, best = text[i + lo : i + hi + 1], None
        for pat in ("\n", None, " "):
            ps = (
                [m.start() for m in SENT.finditer(w)]
                if pat is None
                else [k for k, c in enumerate(w) if c == pat]
            )
            if ps:
                best = min(ps, key=lambda p: (abs(lo + p - target), p))
                break
        j = i + (lo + best if best is not None else target)
        out.append((i, j))
        i = j
        while i < n and text[i].isspace():
            i += 1
    if i < n:
        out.append((i, n))
    return out


def main(src, loc_dir, dst):
    total = 0
    with open(dst, "w", encoding="utf-8", newline="\n") as w:
        for o in read_documents(src):
            parts = body_parts(o, loc_dir)
            text = "\n".join(x for _, x in parts)
            for no, (a, b) in enumerate(cut(text), 1):
                st, loc = 0, []
                for k, x in parts:
                    if st < b and st + len(x) > a:
                        loc.append(k)
                    st += len(x) + 1
                chunk = {
                    "chunk_id": f"{o['id']}#{no:03d}",
                    "doc_id": o["id"],
                    "format": o["format"],
                    "loc": loc,
                    "start": a,
                    "end": b,
                    "text": text[a:b],
                }
                w.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                total += 1
    print(f"청크 {total:,}개")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
