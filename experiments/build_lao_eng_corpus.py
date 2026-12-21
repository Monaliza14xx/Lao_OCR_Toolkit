#!/usr/bin/env python3
"""Build a Lao + English line corpus from the Lao laws sheet and a news text file.

Law documents in sheet rows used by the benchmark are never downloaded, and any
line sharing a long run of text with the benchmark ground truth is dropped.
Splits are made by document, and no line appears in more than one split.

English: the sources hold very little, so English-only and mixed lines are made
from the system word list. They are also written to train_eng_synth.txt.

Usage:
  .venv/bin/python experiments/build_lao_eng_corpus.py --news pasaxon_dt.txt \\
      --bench_gt laws_pilot/annotations.json \\
      --sheet "https://docs.google.com/spreadsheets/d/<ID>/export?format=xlsx"
"""

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen_data_from_text import normalize_lao_text  # noqa: E402

BENCH_ROWS = range(8, 25)
DEV_DOCS = ("law_000", "law_001", "law_002", "law_003")  # the only benchmark docs studied for patterns
MONTHS = "ມັງກອນ ກຸມພາ ມີນາ ເມສາ ພຶດສະພາ ມິຖຸນາ ກໍລະກົດ ສິງຫາ ກັນຍາ ຕຸລາ ພະຈິກ ທັນວາ".split()
SHINGLE = 30  # shared characters (spaces ignored) that mark a line as benchmark text
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
LAO_DIGITS = str.maketrans("0123456789", "໐໑໒໓໔໕໖໗໘໙")
ALLOWED = re.compile(r"^[ກ-ໟ -~“”‘’–…]+$")
FIXES = str.maketrans({"：": ":", "％": "%", "，": ",", "（": "(", "）": ")", "；": ";", "—": "–", "\t": " ", "\xa0": " "})


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (corpus builder)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def word_links(xlsx):
    """{sheet row: document id} from the Word-file column (I) of the first sheet."""
    with zipfile.ZipFile(xlsx) as z:
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rels = ET.fromstring(z.read("xl/worksheets/_rels/sheet1.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    links = {}
    for h in sheet.findall(".//m:hyperlink", NS):
        m = re.fullmatch(r"I(\d+)(?::.*)?", h.get("ref"))
        url = target.get(h.get("{%s}id" % NS["r"]), "")
        doc = re.search(r"(?:/d/|[?&]id=)([\w-]{20,})", url)
        if m and doc:
            links[int(m.group(1))] = doc.group(1)
    return links


def docx_text(path):
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    return "\n".join("".join(t.text or "" for t in p.iter(w + "t")) for p in root.iter(w + "p"))


def download_doc(row, doc_id, out):
    path = out / f"row{row:03d}.txt"
    if path.exists():
        return row, "cached"
    try:
        data = fetch(f"https://docs.google.com/document/d/{doc_id}/export?format=txt")
        if data.lstrip().startswith(b"<"):
            raise ValueError("got a web page, not text")
        text = data.decode("utf-8", "replace")
    except Exception:
        try:  # Word file stored on Drive, not converted to Google Docs
            blob = out / f"row{row:03d}.docx"
            blob.write_bytes(fetch(f"https://drive.usercontent.google.com/download?id={doc_id}&export=download&confirm=t"))
            text = docx_text(blob)
        except Exception as e:
            return row, f"failed: {type(e).__name__}"
    lao = sum("຀" <= c <= "໿" for c in text)
    if lao < 0.4 * len(re.sub(r"\s", "", text)):
        return row, "skipped: not Unicode Lao (old font encoding)"
    path.write_text(text, encoding="utf-8")
    return row, "ok"


def clean(line):
    line = re.sub(r"[-\xad¬​-‍⁠﻿•]", "", line.translate(FIXES))
    line = re.sub(r"^\s*\*\s+", "", line)
    line = re.sub(r"([ັິ-ຼ່-ໍ])\1+", r"\1", line.replace("ເເ", "ແ"))
    return normalize_lao_text(line)


def pack(line, lengths, rng):
    """Cut a paragraph into line-sized pieces at spaces (or before a leading vowel)."""
    parts = []
    for tok in line.split(" "):
        while len(tok) > 60:
            cuts = [m.start() for m in re.finditer("[ເ-ໄ]", tok[20:60])]
            if not cuts:
                break
            parts.append((tok[:20 + cuts[-1]], ""))
            tok = tok[20 + cuts[-1]:]
        parts.append((tok, " "))
    piece, sep, limit = "", "", rng.choice(lengths)
    for tok, after in parts:
        if piece and len(piece) + len(sep) + len(tok) > limit:
            yield piece
            piece, limit = tok, rng.choice(lengths)
        else:
            piece += sep + tok
        sep = after
    if piece:
        yield piece


def squash(s):
    return re.sub(r"\s", "", s)


def english_line(words, length, rng):
    out = []
    while len(" ".join(out)) < length:
        r = rng.random()
        if r < 0.08:
            w = str(rng.randint(0, 2030)) + rng.choice(["", "", "%", ".5", "/2025"])
        else:
            w = rng.choice(words)
            if r < 0.20:
                w = w.capitalize()
            elif r < 0.24:
                w = w.upper()
        if rng.random() < 0.10:
            w = rng.choice(['"{}"', "({})", "{},", "{}.", "{};", "{}:", "{}?"]).format(w)
        out.append(w)
    return " ".join(out)


def roman(n):
    s = ""
    for v, t in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            s, n = s + t, n - v
    return s


def mixed_line(lao_line, words, rng):
    if rng.random() < 0.15:
        return f"{rng.choice(['ພາກທີ', 'ໝວດທີ'])} {roman(rng.randint(1, 30))}"
    eng = " ".join(rng.choice(words) for _ in range(rng.randint(1, 3)))
    eng = rng.choice([eng.upper(), eng.title(), eng])
    toks = lao_line[:50].split(" ")
    toks.insert(rng.randint(0, len(toks)), rng.choice(["({})", "{}"]).format(eng))
    return normalize_lao_text(" ".join(toks))


def wrapped(text, rng):
    """Cut running text into full-width lines, as justified pages do: also mid-phrase."""
    limit, piece = rng.randint(75, 90), ""
    for syllable in re.split("(?<= )|(?=[ເ-ໄ])", text):
        if piece and len(piece) + len(syllable) > limit:
            yield piece.strip()
            piece, limit = syllable, rng.randint(75, 90)
        else:
            piece += syllable
    if piece.strip():
        yield piece.strip()


def pattern_line(lao_line, rng):
    """Line shapes seen in the dev laws, filled with random numbers and training text."""
    n, text = rng.randint(1, 130), lao_line[:rng.randint(20, 70)].strip(" ,.;:")
    date = f"ວັນທີ {rng.randint(1, 31)} ເດືອນ{rng.choice(MONTHS)} ປີ {rng.randint(1990, 2026)}"
    return rng.choice([
        str(rng.randint(1, 99)), str(rng.randint(1, 99)), str(rng.randint(1, 99)),
        f"ມາດຕາ {n}", f"ມາດຕາ {n} (ປັບປຸງ)", f"ມາດຕາ {n} {text}", f"ມາດຕາ {n} (ໃໝ່) {text}",
        f"{rng.randint(1, 15)}. {text};", f"{rng.randint(1, 15)}. {text}.",
        f"ໝວດທີ {roman(rng.randint(1, 20))}", f"ພາກທີ {roman(rng.randint(1, 20))}",
        f"ເລກທີ {n}/{rng.choice(['ສພຊ', 'ປປທ', 'ນຍ', 'ລບ'])}",
        f"ນະຄອນຫຼວງວຽງຈັນ, {date}", f"ລົງ{date}.",
    ])


def news_documents(path):
    doc = []
    for line in open(path, encoding="utf-8", errors="replace"):
        doc.append(line)
        if line.startswith("ຂ່າວ:") or len(doc) >= 60:
            yield doc
            doc = []
    if doc:
        yield doc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True, help="export URL of the Google Sheet that lists the law documents")
    ap.add_argument("--news", required=True, type=Path)
    ap.add_argument("--bench_gt", required=True, type=Path, help="benchmark annotations.json")
    ap.add_argument("--output_dir", type=Path, default=Path("data/corpus_lao_eng"))
    ap.add_argument("--words", type=Path, default=Path("/usr/share/dict/words"))
    ap.add_argument("--english", type=float, default=0.15, help="English-only share of all lines")
    ap.add_argument("--mixed", type=float, default=0.05, help="mixed Lao+English share of all lines")
    ap.add_argument("--patterns", type=float, default=0.06, help="headings, numbered items, dates, page numbers")
    ap.add_argument("--lao_digits", type=float, default=0.25, help="share of digit lines rewritten in Lao digits")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = args.output_dir
    docs_dir = out / "law_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    xlsx = out / "sheet.xlsx"
    if not xlsx.exists():
        xlsx.write_bytes(fetch(args.sheet))
    links = {r: d for r, d in word_links(xlsx).items() if r not in BENCH_ROWS}
    print(f"[sheet] {len(links)} Word documents outside benchmark rows {BENCH_ROWS[0]}-{BENCH_ROWS[-1]}")
    with ThreadPoolExecutor(4) as pool:
        status = dict(pool.map(lambda kv: download_doc(*kv, docs_dir), sorted(links.items())))
    print("[download]", dict(Counter(status.values())))

    bench = [clean(a["text"]) for a in json.loads(args.bench_gt.read_text(encoding="utf-8"))["annotations"]]
    slugs = [a["doc_slug"] for a in json.loads(args.bench_gt.read_text(encoding="utf-8"))["annotations"]]
    lengths = [len(t) for t, d in zip(bench, slugs) if len(t) >= 8 and d.startswith(DEV_DOCS)]
    joined = squash("".join(bench))
    shingles = {joined[i:i + SHINGLE] for i in range(len(joined) - SHINGLE + 1)}

    def is_bench(s):
        s = squash(s)
        return any(s[i:i + SHINGLE] in shingles for i in range(len(s) - SHINGLE + 1))

    documents = [("law", open(p, encoding="utf-8-sig").read().splitlines()) for p in sorted(docs_dir.glob("row*.txt"))
                 if int(p.stem[3:]) not in BENCH_ROWS]
    documents += [("news", d) for d in news_documents(args.news)]

    splits = {"train": [], "val": [], "test": []}
    dropped = Counter()
    for source, doc in documents:
        h = int(hashlib.md5("".join(doc).encode()).hexdigest(), 16) % 100
        split = "test" if h < 3 else "val" if h < 6 else "train"
        for para in doc:
            para = clean(para)
            if not para:
                continue
            if not ALLOWED.match(para):
                dropped["unsupported character"] += 1
                continue
            cut = wrapped(para, rng) if len(para) > 90 and rng.random() < 0.6 else pack(para, lengths, rng)
            for line in cut:
                if len(line) < 2 or len(line) > 100:
                    dropped["too short or long"] += 1
                elif is_bench(line):
                    dropped["benchmark text"] += 1
                else:
                    splits[split].append((source, line))

    words = [w for w in args.words.read_text().split() if 2 <= len(w) <= 10 and w.isascii() and w.isalpha()]
    seen, synth = set(), []
    for name in ("test", "val", "train"):  # a repeated line stays in the earliest of these
        lines = []
        for source, line in splits[name]:
            if re.search(r"\d", line) and rng.random() < args.lao_digits:
                line = line.translate(LAO_DIGITS)
            if line not in seen:
                seen.add(line)
                lines.append((source, line))
        n_lao = len(lines)
        total = n_lao / (1 - args.english - args.mixed)
        extra = [("english", english_line(words, rng.choice(lengths), rng)) for _ in range(int(total * args.english))]
        extra += [("mixed", mixed_line(rng.choice(lines)[1], words, rng)) for _ in range(int(total * args.mixed))]
        extra = [(s, l) for s, l in extra if l not in seen and not seen.add(l) and not is_bench(l)]
        # not de-duplicated: page numbers and headings really do repeat
        shaped = [("pattern", pattern_line(rng.choice(lines)[1], rng)) for _ in range(int(total * args.patterns))]
        shaped = [(s, l.translate(LAO_DIGITS) if rng.random() < args.lao_digits else l) for s, l in shaped]
        lines += extra + [(s, l) for s, l in shaped if not is_bench(l)]
        rng.shuffle(lines)
        (out / f"{name}.txt").write_text("".join(l + "\n" for _, l in lines), encoding="utf-8")
        if name == "train":
            synth = [l for s, l in lines if s == "english"]
        print(f"[{name}] {len(lines):,} lines", dict(Counter(s for s, _ in lines)))
    (out / "train_eng_synth.txt").write_text("".join(l + "\n" for l in synth), encoding="utf-8")
    (out / "download_status.json").write_text(json.dumps(status, indent=1))
    print("[dropped]", dict(dropped))


if __name__ == "__main__":
    main()
