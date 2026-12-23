#!/usr/bin/env python3
"""Extra lines with the circled numbers ①-⑳ of Lao textbooks (gen_data_from_text.py draws the circles).

    python3 experiments/make_circled_text.py [--count 3000] --avoid FOLDER [FOLDER ...]

As seen in 3 textbooks: 65% are a title or task ("③ ອາຫານຂອງສັດກິນພືດ"), 20% sums in columns
("⑤ 94 - 89 ⑥ 70 - 61"), 15% words in columns. The titles are real lines that are in no training text yet.
No line equals a benchmark label or shares a 30-character piece with one.
Writes data/corpus_lao_eng/train_circled_<count>.txt.
"""
import argparse
import random
import re
from collections import Counter
from pathlib import Path

from make_text_v2 import CORPUS, normalize_lao_text, pieces, read

CIRCLED = [chr(c) for c in range(0x2460, 0x2474)]   # ① to ⑳
TITLE = re.compile(r"[ກ-ໝ][ກ-ໝະ-ໍ]*(?:,? [ກ-ໝະ-ໍ]+)*[.:?]?")


def number(r):
    """0 to 19 for ① to ⑳: ①-⑨ are the most common, but the others need enough examples to be learned."""
    return r.choices(range(20), [10] * 9 + [6] * 11)[0]


def columns(r, make, most):
    n = r.randint(1, most)
    first = min(number(r), 20 - n)
    return " ".join(f"{CIRCLED[first + i]} {make()}" for i in range(n))


def sums(r):
    top, sign = r.choice([20, 100, 1000]), r.choice(["+", "-", "×", ""])

    def one():
        a, b = r.randint(1, top), r.randint(1, 12 if sign == "×" else top)
        return f"{max(a, b)} {sign} {min(a, b)}" if sign else str(a)
    return columns(r, one, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--avoid", nargs="+", type=Path, required=True, help="folders with benchmark labels (*.gt.txt)")
    args = ap.parse_args()
    bench = []
    for d in args.avoid:
        labels = [normalize_lao_text(f.read_text(encoding="utf-8")) for f in sorted(d.glob("*.gt.txt"))]
        assert labels, f"no labels in {d}"
        bench += labels
    solid = lambda l: re.sub(r"[\s①-⑳]", "", l)
    bank, used = {h for l in bench for h in pieces(l)}, {solid(l) for l in bench}
    known = used | {solid(l) for l in read(CORPUS / "train_400k_v4.txt")}
    r = random.Random(47)
    titles = sorted({l for l in map(normalize_lao_text, read(CORPUS / "train.txt"))
                     if 8 <= len(l) <= 60 and TITLE.fullmatch(l) and solid(l) not in known})
    words = [w for w in map(normalize_lao_text, read(CORPUS / "lao_dict.txt")) if 2 <= len(w) <= 10 and TITLE.fullmatch(w)]
    r.shuffle(titles)
    kinds = {"title": lambda: f"{CIRCLED[number(r)]} {titles.pop()}", "sums": lambda: sums(r),
             "words": lambda: columns(r, lambda: r.choice(words), 4)}
    n_sums, n_words = args.count * 20 // 100, args.count * 15 // 100
    seen, out = set(), []
    for kind, count in (("title", args.count - n_sums - n_words), ("sums", n_sums), ("words", n_words)):
        while count:
            l = kinds[kind]()
            if l not in seen and solid(l) not in used and not any(h in bank for h in pieces(l)):
                seen.add(l)
                out.append(l)
                count -= 1
    r.shuffle(out)
    path = CORPUS / f"train_circled_{args.count}.txt"
    path.write_text("".join(l + "\n" for l in out), encoding="utf-8")
    per = Counter(c for l in out for c in l if c in CIRCLED)
    print(f"{path}: {len(out):,} lines; {len(titles):,} unused titles left; " + " ".join(f"{c}{per[c]}" for c in CIRCLED))


if __name__ == "__main__":
    main()
