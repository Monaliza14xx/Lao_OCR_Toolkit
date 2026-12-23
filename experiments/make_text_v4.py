#!/usr/bin/env python3
"""Fourth version of the 50k training text: the v3 text with number, date and bill lines as real papers print them.

    python3 experiments/make_text_v4.py [--avoid FOLDER ...] [--large 400000]

Reads train_50k_v3.txt and writes train_50k_v4.txt in data/corpus_lao_eng/. The share of each kind of line stays the
same; only the style changes. All other lines stay the same and in the same place, so v3 and v4 can be compared.

  400  number lines as stamped:  ເລກທີ 026/ປປທ
  300  date lines as stamped:    ນະຄອນຫຼວງວຽງຈັນ, ວັນທີ 22/06/18, 05 JUL 2018, 09 ມັງກອນ 2019, 10.9.2014
  300  bill lines with Lao and English:  ລາຍການ Description, ວັນທີ Date: 12/05/2025
  and money with dots becomes money with commas in made-up bill lines, until both are equally common

The office codes are those found in train.txt, picked evenly. No new line equals a benchmark line or shares a
30-character piece with one. v3 lines like that are swapped for more number lines; only short lines without a digit,
such as a chapter heading, may be in both.

--large N also writes train_<N>k_v4.txt, and the 100k and 200k texts if N is larger. Each text is the first part of the
next one, and all start with the 50k text. Each further 50,000 lines are 37,400 unused lines of train.txt and 12,600
made-up lines, of the same kinds as in the 50k text.
"""

import argparse
import calendar
import random
import re
from collections import Counter
from pathlib import Path

from make_text_v2 import CORPUS, DOCS, HALF, LONG, MAX_LEN, MONTHS, PLACES, ROOT, SCIENCE, SHORT_REPEAT, Maker, broken
from make_text_v2 import normalize_lao_text, pieces, read
from make_text_v3 import CODE, D, office_line

NEW = {"number": 400, "date": 300, "bill": 300}
OLD = {  # which v3 lines each kind replaces
    "number": rf"^(ສະບັບ)?ເລກທີ ?:? ?{D}+ ?/ ?[ກ-ຮໜໝ.]+$",
    "date": rf"^[ກ-ໝະ-ໍ]{{4,}}, ?ວັນທີ ?{D}+ ",
    "bill": r"ກີບ|LAK|ໃບເກັບເງິນ|ໃບແຈ້ງໜີ້|ໃບບິນ|^ລວມ|^ຮັບເງິນ",
}
ENGLISH_MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
DOT_MONEY = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?![\d.,])")
COMMA_MONEY = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d.,])")
HEADS = [x.split(":") for x in (
    "ລາຍການ:Description|ຈຳນວນ:Quantity|ຈຳນວນ:Qty|ລາຄາ:Price|ລາຄາຫົວໜ່ວຍ:Unit Price|ຫົວໜ່ວຍ:Unit|ລວມ:Total|ລວມເງິນ:Amount|"
    "ລວມທັງໝົດ:Grand Total|ອາກອນມູນຄ່າເພີ່ມ:VAT|ສ່ວນຫຼຸດ:Discount|ໝາຍເຫດ:Remark|ລຳດັບ:No|ຜູ້ຮັບເງິນ:Receiver|ຜູ້ຈ່າຍເງິນ:Payer|"
    "ຊື່ລູກຄ້າ:Customer Name|ທີ່ຢູ່:Address|ໂທ:Tel|ໃບຮັບເງິນ:RECEIPT|ໃບເກັບເງິນ:TAX INVOICE|ໃບແຈ້ງໜີ້:INVOICE|ໃບສະເໜີລາຄາ:QUOTATION").split("|")]


def number(r, codes):
    n = r.choice([r.randint(1, 99), r.randint(1, 399), r.randint(1, 399), r.randint(1, 1999)])
    width = r.choices([0, 2, 3, 4], [25, 20, 40, 15])[0]
    slash = r.choices(["/", "/ ", " /"], [80, 10, 10])[0]
    return f"ເລກທີ {n:0{width}d}{slash}{r.choice(codes)}"


def date(r, codes):
    m, y = r.randint(1, 12), r.randint(2000, 2026)
    d = r.randint(1, calendar.monthrange(y, m)[1])
    text = r.choices([
        f"{d:02d}/{m:02d}/{y % 100:02d}", f"{d:02d} {ENGLISH_MONTHS[m - 1]} {y}", f"{d:02d} {MONTHS[m - 1]} {y}",
        f"{d}.{m}.{y}", f"{d:02d}.{m:02d}.{y}", f"{d}/{m}/{y}", f"{d:02d}-{m:02d}-{y}"], [30, 20, 25, 8, 9, 4, 4])[0]
    place = r.choices(["ນະຄອນຫຼວງວຽງຈັນ, ", r.choice(list(PLACES)) + ", ", ""], [60, 25, 15])[0]
    return f"{place}ວັນທີ {text}"


def bill(r, codes):
    lao, english = r.choice(HEADS)
    money = f"{r.choice([r.randint(5, 999), r.randint(5, 9999)]) * 1000:,}"
    d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(2018, 2026)
    a, b = r.sample(HEADS[:9], 2)
    return r.choice([
        lambda: f"{lao} {english}", lambda: f"{lao} / {english}", lambda: f"{lao} ({english})",
        lambda: f"{a[0]} {a[1]} {b[0]} {b[1]}",
        lambda: f"ວັນທີ Date: {d:02d}/{m:02d}/{y}", lambda: f"ວັນທີ / Date {d}/{m}/{y}",
        lambda: f"ເລກທີ No: {r.randint(1, 99999):05d}", lambda: f"ເລກທີ / No. {r.randint(1, 9999):04d}",
        lambda: f"ລວມ Total {money}", lambda: f"ລວມທັງໝົດ Grand Total: {money} ກີບ", lambda: f"ລວມເງິນ Amount {money} LAK",
        lambda: f"ອາກອນມູນຄ່າເພີ່ມ VAT {r.choice([7, 10])}% {money}", lambda: f"ໂທ Tel: 020 {r.randint(2000, 9999)} {r.randint(0, 9999):04d}",
    ])()


def larger(size, first, train, codes, ok, r):
    """The 50k text, then blocks of 50,000 new lines."""
    counts = Counter(t for l in train for t in re.findall("[\u0E80-\u0EFF]+", l))
    words = [w for w in read(CORPUS / "lao_dict.txt") if re.fullmatch("[ກ-ໝ]{3,12}", w) and counts[w] >= 5 and not broken(w)]
    m = Maker(r, words)
    kinds = [(m.textbook, DOCS), (m.id_card, DOCS), (m.invoice, DOCS), (m.bill, DOCS), (m.science, SCIENCE)]
    kinds += [(lambda f=f: f(r, codes), n) for f, n in ((number, NEW["number"]), (date, NEW["date"]), (bill, NEW["bill"]))]
    kinds += [(lambda k=k: office_line(k, r, codes), 200) for k in ("number", "reference", "name")]
    seen, out = set(first), list(first)
    pool = [l for l in dict.fromkeys(train) if l not in seen and ok(l)]
    r.shuffle(pool)
    print(f"\n{len(pool):,} unused real lines for the large text")
    while len(out) < size:
        block, short = [], Counter()
        for make, count in kinds:
            got = tries = 0
            while got < count:
                tries += 1
                assert tries < 200 * count, "cannot make enough different lines"
                l = normalize_lao_text(make()).strip()
                if r.random() < 0.25:  # the makers write dots twice as often as commas
                    l = DOT_MONEY.sub(lambda x: x[0].replace(".", ","), l)
                if not ok(l) or (l in seen if len(l) >= LONG else short[l] >= SHORT_REPEAT):
                    continue
                seen.add(l)
                short[l] += 1
                block.append(l)
                got += 1
        while len(block) < HALF:
            assert pool, "not enough real lines"
            l = pool.pop()
            if l not in seen or len(l) < LONG:
                seen.add(l)
                block.append(l)
        r.shuffle(block)
        out += block
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--avoid", nargs="*", type=Path, default=[], help="folders with benchmark labels to keep out of the text")
    ap.add_argument("--large", type=int, default=0, metavar="N", help="also write a text of N lines (a multiple of 50,000)")
    args = ap.parse_args()
    assert args.large % HALF == 0, "--large must be a multiple of 50,000"
    r = random.Random(44)
    v3, train = read(CORPUS / "train_50k_v3.txt"), read(CORPUS / "train.txt")
    assert len(v3) == HALF, "run experiments/make_text_v3.py first"

    bench = []
    for d in [ROOT / "data/colab/real_law_ft", ROOT / "data/colab/test_law", *args.avoid]:
        labels = sorted(d.glob("*.gt.txt")) + sorted(d.glob("*.pred.txt"))
        assert labels, f"no labels in {d}"
        bench += [normalize_lao_text(f.read_text(encoding="utf-8")) for f in labels]
    marks = [l for n in ("val_10k", "test_novel", "test_old_style") for l in read(CORPUS / f"{n}.txt")]
    solid = lambda l: l.replace(" ", "")
    bench_solid, bench_bank = {solid(l) for l in bench}, {h for l in bench for h in pieces(l)}
    bank, held = bench_bank | {h for l in marks for h in pieces(l)}, set(marks)
    known = set("".join(v3))
    ok = lambda l: (2 <= len(l) <= MAX_LEN and not broken(l) and set(l) <= known and solid(l) not in bench_solid
                    and not any(h in bank for h in pieces(l)) and (len(l) < LONG or l not in held))
    # short lines without a digit, such as a title, may be in both: they are common words
    close = lambda l: any(h in bench_bank for h in pieces(l)) or (solid(l) in bench_solid and (len(l) >= LONG or re.search(D, l)))

    found = Counter(c for l in train for c in CODE.findall(l))
    codes = [c for c, n in found.items() if n >= 3 and ok(c)]
    real = set(train) | set(read(CORPUS / "train_100k.txt"))
    out, seen, short, samples, used = list(v3), set(v3), Counter(v3), {}, set()
    must = [i for i, l in enumerate(v3) if close(l)]

    def fill(rows, kind):
        got = []
        while len(got) < len(rows):
            l = normalize_lao_text({"number": number, "date": date, "bill": bill}[kind](r, codes))
            if not ok(l) or (l in seen if len(l) >= LONG else short[l] >= SHORT_REPEAT):
                continue
            seen.add(l)
            short[l] += 1
            got.append(l)
        for i, l in zip(rows, got):
            out[i] = l
        used.update(rows)
        samples[kind] = samples.get(kind, []) + got

    for kind, count in NEW.items():
        rows = [i for i, l in enumerate(v3) if i not in used and re.search(OLD[kind], l) and (kind != "bill" or l not in real)]
        first = [i for i in rows if i in set(must)]
        rest = [i for i in rows if i not in set(must)]
        fill((first + r.sample(rest, max(0, count - len(first))))[:max(count, len(first))], kind)
    left = [i for i in must if i not in used]
    fill(left, "number")

    dots = [i for i, l in enumerate(out) if i not in used and l not in real and DOT_MONEY.search(l) and not re.search(r"\d,\d", l)]
    r.shuffle(dots)
    count = lambda p: sum(bool(p.search(l)) for l in out)
    before, swapped = (count(COMMA_MONEY), count(DOT_MONEY)), 0
    for i in dots:
        if 2 * swapped >= before[1] - before[0]:
            break
        l = DOT_MONEY.sub(lambda m: m[0].replace(".", ","), out[i])
        if ok(l) and l not in seen:
            seen.add(l)
            out[i], swapped = l, swapped + 1

    (CORPUS / "train_50k_v4.txt").write_text("".join(l + "\n" for l in out), encoding="utf-8")
    print(f"{len(codes)} office codes; {len(must)} v3 lines were too close to the benchmark")
    print(f"{sum(a != b for a, b in zip(v3, out)):,} of {len(out):,} lines changed; {swapped:,} of them only from dots to commas")
    print("lines with comma / dot money: before", before, "after", (count(COMMA_MONEY), count(DOT_MONEY)))
    for kind, got in samples.items():
        print(f"\n{kind} {len(got)}")
        for l in r.sample(got, 14):
            print("   ", l)

    if args.large:
        big = larger(args.large, out, train, codes, ok, random.Random(45))
        for n in sorted({n for n in (100_000, 200_000) if n < args.large} | {args.large}):
            name = f"train_{n // 1000}k_v4.txt"
            (CORPUS / name).write_text("".join(l + "\n" for l in big[:n]), encoding="utf-8")
            print(f"{name}: {n:,} lines, {len(set(big[:n])):,} different")


if __name__ == "__main__":
    main()
