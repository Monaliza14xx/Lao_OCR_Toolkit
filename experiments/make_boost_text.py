#!/usr/bin/env python3
"""Extra training lines for characters the 50k/100k/200k texts have too few of.

    python3 experiments/make_boost_text.py

Writes data/corpus_lao_eng/train_boost_5k.txt (5,000 lines), to be added in full to every size,
so the size comparison stays fair:

  ~2,000 lines with Lao digits ໐-໙  training lines not in train_200k, digits written in Lao
  ~1,500 lines with ໊ ໋ ໌            every such unused training line, plus real words with these marks
                                     put into other unused lines
  ~1,500 lines with rare symbols     e-mail, web, money, maths, references, file paths, ranges

Lines come only from the training text (never val, test or benchmark), none is in train_200k,
and none shares a 30-character piece with val_10k or test_novel.
"""

import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from build_lao_eng_corpus import LAO_DIGITS, pattern_line  # noqa: E402
from gen_data_from_text import normalize_lao_text  # noqa: E402
from make_size_texts import LONG, pieces  # noqa: E402

CORPUS = ROOT / "data" / "corpus_lao_eng"
OLD_TEST = Path.home() / "Downloads" / "txt" / "final" / "test_corpus.txt"
MARKS = "໊໋໌"
MAX_LEN = 100
SYMBOLS = ">#\\$@=_[]&…'+–!‘’"


def read(path):
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def piece_of(line, rng, lo=15, hi=45):
    """A run of whole space-separated chunks from a Lao line, about lo-hi characters."""
    chunks = line.split()
    start = rng.randrange(len(chunks))
    out = chunks[start]
    for c in chunks[start + 1:]:
        if len(out) + 1 + len(c) > hi:
            break
        out += " " + c
    return out if len(out) >= lo or len(chunks) == 1 else line[:hi]


def insert_word(host, word, rng):
    """Put a word into a line at a space, keeping the line short enough."""
    host = piece_of(host, rng, 25, MAX_LEN - len(word) - 10)
    parts = host.split(" ")
    at = rng.randint(0, len(parts))
    return " ".join(parts[:at] + [word] + parts[at:])


def symbol_line(lao, words, rng):
    w = lambda: rng.choice(words)
    n = lambda a=1, b=999: rng.randint(a, b)
    tld = rng.choice(["la", "com", "org", "gov.la", "edu.la", "net"])
    templates = [
        lambda: f"ອີເມວ: {w()}.{w()}@{w()}.{tld}",
        lambda: f"{lao} ({w()}_{w()}@{w()}.{tld})",
        lambda: f"www.{w()}.{tld}/{w()}_{w()}",
        lambda: f"{lao}: https://{w()}.{tld}/{w()}?id={n()}&page={n(1, 50)}",
        lambda: f"{lao} ${n(1, 99):,},{n(100, 999)}",
        lambda: f"ລາຄາ US$ {n(1, 9999):,} {lao}",
        lambda: f"#{w()} #{w()} {lao}",
        lambda: f"{lao} [{n(1, 60)}]",
        lambda: f"[{n(1, 9)}] {lao}",
        lambda: f"x = {n(1, 99)} + {n(1, 99)} > {n(1, 99)}",
        lambda: f"{lao} {n(1, 99)}% > {n(1, 99)}%",
        lambda: f"{w().capitalize()} & {w().capitalize()} Co., Ltd",
        lambda: f"C:\\{w()}\\{w()}\\{w()}_{n()}.docx",
        lambda: f"{lao}…",
        lambda: f"{lao} ‘{w()}’",
        lambda: f"'{w()}' {lao}",
        lambda: f"{lao} {n(1990, 2020)}–{n(2021, 2030)}",
        lambda: f"{lao}!",
        lambda: f"{lao} + {lao[:12].strip()}",
        lambda: f"{w()}_{w()}_{n(1, 99)} = {n()}",
    ]
    return rng.choice(templates)()


def main():
    rng = random.Random(7)
    train = read(CORPUS / "train.txt")
    used = set(read(CORPUS / "train_200k.txt"))
    unused = [l for l in dict.fromkeys(train) if l not in used]
    rng.shuffle(unused)
    words = [w for w in (x.strip().lower() for x in open("/usr/share/dict/words", encoding="utf-8"))
             if w.isascii() and w.isalpha() and 3 <= len(w) <= 9]

    taken = set()

    def take(pred, n):
        out = []
        for l in unused:
            if len(out) == n:
                break
            if l not in taken and pred(l):
                taken.add(l)
                out.append(l)
        return out

    # 1. Lao digits: real lines with several digits, plus headings, dates and numbers
    digit_lines = [l.translate(LAO_DIGITS) for l in take(lambda l: len(re.findall("[0-9]", l)) >= 3 and re.search("[\u0E80-\u0EFF]{6}", l) is not None, 1620)]
    hosts = take(lambda l: re.search("[\u0E80-\u0EFF]{10}", l) is not None, 540)
    digit_lines += [pattern_line(h, rng).translate(LAO_DIGITS) for h in hosts]

    # 2. Rare marks: every unused real line that has one, then real words put into other lines
    mark_lines = take(lambda l: any(m in l for m in MARKS), 1620)
    vocab = {m: sorted({t.strip(".,;:()\"“”?!") for l in train for t in l.split() if m in t and len(t) <= 14 and not re.search("[\u0EC8-\u0ECC]{2}", t)})
             for m in MARKS}
    want = {"໊": 560, "໋": 430, "໌": 430}
    for m in MARKS:
        have = sum(m in l for l in mark_lines)
        hosts = take(lambda l: not any(c in l for c in MARKS) and re.search("[\u0E80-\u0EFF]{10}", l) is not None,
                     max(0, want[m] - have))
        mark_lines += [insert_word(h, rng.choice(vocab[m]), rng) for h in hosts]
    mark_lines = mark_lines[:1620]
    while len(mark_lines) < 1620:  # top up with a second word in a new line
        m = rng.choice(MARKS)
        h = take(lambda l: not any(c in l for c in MARKS) and re.search("[\u0E80-\u0EFF]{10}", l) is not None, 1)[0]
        mark_lines.append(insert_word(h, rng.choice(vocab[m]), rng))

    # 3. Rare symbols in Lao context
    hosts = take(lambda l: re.search("[\u0E80-\u0EFF]{10}", l) is not None, 1620)
    symbol_lines = [symbol_line(piece_of(h, rng).rstrip(" ,.;:!?"), words, rng) for h in hosts]

    lines = [normalize_lao_text(l) for l in digit_lines + mark_lines + symbol_lines]
    lines = [l for l in lines if 2 <= len(l) <= MAX_LEN]

    # Nothing from val, test or the old test; no 30-character piece shared with val or test
    held = read(CORPUS / "val_10k.txt") + read(CORPUS / "test_novel.txt") + read(CORPUS / "test_old_style.txt")
    held_set = set(held) | (set(read(OLD_TEST)) if OLD_TEST.exists() else set())
    bank = {h for l in held for h in pieces(l)}
    before = len(lines)
    lines = [l for l in lines if l not in used and l not in held_set and not any(h in bank for h in pieces(l))]
    seen = set()
    lines = [l for l in lines if len(l) < LONG or not (l in seen or seen.add(l))]
    rng.shuffle(lines)
    lines = lines[:5000]  # about 8% extra was made, for the lines the checks drop
    (CORPUS / "train_boost_5k.txt").write_text("".join(l + "\n" for l in lines), encoding="utf-8")
    print(f"{len(lines):,} lines written ({before - len(lines)} dropped by the overlap checks)\n")

    # What the extra lines add to the 50k set
    base = Counter("".join(read(CORPUS / "train_50k.txt")))
    extra = Counter("".join(lines))
    lao_digits = lambda c: sum(c[d] for d in "໐໑໒໓໔໕໖໗໘໙")
    print(f"{'':12s}{'50k':>9s}{'extra':>9s}{'50k + extra':>13s}")
    rows = [("Lao digits", lao_digits(base), lao_digits(extra))] + [(s, base[s], extra[s]) for s in MARKS + SYMBOLS]
    for name, a, b in rows:
        print(f"{name:12s}{a:9,d}{b:9,d}{a + b:13,d}")


if __name__ == "__main__":
    main()
