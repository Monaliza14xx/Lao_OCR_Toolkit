#!/usr/bin/env python3
"""Third version of the 50k and 100k training texts: the v2 text plus office lines (number, date, title, signature).

    python3 experiments/make_text_v3.py [--avoid FOLDER ...]

Reads train_100k_v2.txt and writes train_50k_v3.txt and train_100k_v3.txt in data/corpus_lao_eng/. In each 50,000
lines, 2,000 plain old lines are swapped for office lines. All other lines stay the same and in the same place, so a
model trained on v2 and one trained on v3 can be compared. The 2,000 lines are:

  700  number lines with the spaces real laws have: ເລກທີ 77/ສພຊ, 78/ ສພຊ, 71 /ສພຊ, 71 / ສພຊ
  400  references: "... ສະບັບເລກທີ 88/ຫກ, ລົງວັນທີ 3 ມັງກອນ 2024"
  400  place and date: "ນະຄອນຫຼວງວຽງຈັນ, ວັນທີ 20 ເດືອນເມສາ ປີ 2026"
  200  titles alone, as above a signature: "ຫົວໜ້າ...", "ລັດຖະມົນຕີ..."
  100  lines about ລາຍເຊັນ and ຕາປະທັບ
  200  names, as under a stamp (random, not real people)

Up to half of them (all titles) are lines of train.txt that no training text uses yet: titles, references and
signature lines are from news and laws; most number and date lines there were made up by build_lao_eng_corpus.py.
The rest is made up here, with the office codes found in train.txt.
No new line is a benchmark line or shares a 30-character piece with one. --avoid adds folders with .gt.txt /
.pred.txt labels to the benchmark, and also swaps out v2 lines that share such a piece.
"""

import argparse
import calendar
import random
import re
from collections import Counter
from pathlib import Path

from make_text_v2 import CORPUS, GIVEN, HALF, LAO_DIGITS, LONG, MAX_LEN, MONTHS, NEW_SIGNS, PLACES, ROOT, SHORT_REPEAT
from make_text_v2 import SUR_A, SUR_B, broken, normalize_lao_text, pieces, read

OFFICE = {"number": 700, "reference": 400, "date": 400, "title": 200, "signature": 100, "name": 200}
D = "[0-9໐-໙]"
L = "ກ-ຮໜໝ"  # Lao consonants; the range ກ-ໝ would also take the digits ໐-໙
CODE = re.compile(rf"{D}+ ?/ ?([{L}][{L}.]{{0,8}}[{L}])(?=[ ,;)]|$)")
UNUSED = {  # what to look for in train.txt
    "number": rf"^(ສະບັບ)?ເລກທີ ?:? ?{D}+ ?/ ?[{L}.]{{2,}}$",
    "reference": rf"ສະບັບເລກທີ ?{D}+.*ລົງວັນທີ ?{D}",
    "date": rf"^[ກ-ໝະ-ໍ]{{4,}}, ?ວັນທີ ?{D}+ [^,;:()]*{D}{{4}}$",
    "title": r"^(ຮອງ)?(ປະທານ|ລັດຖະມົນຕີ|ຫົວໜ້າ|ນາຍົກລັດຖະມົນຕີ|ເຈົ້າແຂວງ|ເຈົ້າເມືອງ|ຜູ້ອຳນວຍການ|ອະທິການ|ເລຂາທິການ)[^,.;:\d(]{0,32}$",
    "signature": r"ລາຍເຊັນ(?! ?ເອເລັກ)",
}
PAPERS = "ດຳລັດ ຂໍ້ຕົກລົງ ຄຳສັ່ງ ແຈ້ງການ ຄຳແນະນຳ ກົດໝາຍ ມະຕິ ໜັງສືສະເໜີ ບົດລາຍງານ".split()
SIGN = ["ລາຍເຊັນ", "ລາຍເຊັນ ແລະ ຕາປະທັບ", "(ລາຍເຊັນ ແລະ ຕາປະທັບ)"] + [
    f"ລາຍເຊັນ{who}" for who in "ຜູ້ຮ້ອງ ຜູ້ຮັບ ຜູ້ຂໍ ຜູ້ອະນຸມັດ ຜູ້ກວດກາ ຜູ້ສະເໜີ ພະຍານ ຜູ້ປົກຄອງ".split()]


DATE = re.compile(rf"ວັນທີ ?(\d+) (?:ເດືອນ)?({'|'.join(MONTHS)})(?: ປີ)? (\d{{4}})")


def real_date(l):
    """False for a day that does not exist, such as 31 ເມສາ."""
    return all(1 <= int(d) <= calendar.monthrange(int(y), MONTHS.index(m) + 1)[1] for d, m, y in DATE.findall(l))


def office_line(kind, r, codes):
    """One made-up line."""
    number, code = r.choice([r.randint(1, 99), r.randint(1, 999), r.randint(1, 9999)]), r.choice(codes)
    m, year = r.randint(1, 12), r.randint(1986, 2026)
    day, month = r.randint(1, calendar.monthrange(year, m)[1]), MONTHS[m - 1]
    slash = r.choices(["/", "/ ", " /", " / "], [35, 20, 30, 15])[0]
    if kind == "number":
        line = r.choices(["ເລກທີ", "ສະບັບເລກທີ", "ເລກທີ:"], [75, 15, 10])[0] + f" {number}{slash}{code}"
    elif kind == "reference":
        line = f"{r.choice(PAPERS)} ສະບັບເລກທີ {number}{slash}{code}, ລົງວັນທີ {day} {month} {year}"
    elif kind == "date":
        place = r.choice(["ນະຄອນຫຼວງວຽງຈັນ", "ວຽງຈັນ", r.choice(list(PLACES)), r.choice(r.choice(list(PLACES.values())).split())])
        line = f"{place}, ວັນທີ {day} " + r.choice([f"ເດືອນ{month} ປີ {year}", f"{month} {year}", f"{month} {year}"])
    elif kind == "signature":
        line = r.choice(SIGN)
    elif kind == "name":
        line = r.choice(["ປອ", "ທ່ານ", "ທ່ານ ນາງ", "ດຣ", "ຮສ", ""]) + f" {r.choice(GIVEN)} {r.choice(SUR_A)}{r.choice(SUR_B)}"
    else:
        raise ValueError(f"not enough lines in train.txt for {kind}")
    return normalize_lao_text(line.translate(LAO_DIGITS) if r.random() < 0.4 else line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--avoid", nargs="*", type=Path, default=[], help="folders with benchmark labels to keep out of the text")
    args = ap.parse_args()
    r = random.Random(33)
    v2, old, train = read(CORPUS / "train_100k_v2.txt"), set(read(CORPUS / "train_100k.txt")), read(CORPUS / "train.txt")
    assert len(v2) == 2 * HALF, "run experiments/make_text_v2.py first"

    marks = [l for n in ("val_10k", "test_novel", "test_old_style") for l in read(CORPUS / f"{n}.txt")]
    bench = []
    for d in [ROOT / "data/colab/real_law_ft", ROOT / "data/colab/test_law", *args.avoid]:
        labels = sorted(d.glob("*.gt.txt")) + sorted(d.glob("*.pred.txt"))
        assert labels, f"no labels in {d}"
        bench += [normalize_lao_text(f.read_text(encoding="utf-8")) for f in labels]
    solid = lambda l: l.replace(" ", "")
    bench_solid, bench_bank = {solid(l) for l in bench}, {h for l in bench for h in pieces(l)}
    held, bank = set(marks), bench_bank | {h for l in marks for h in pieces(l)}
    known = set("".join(v2)) | NEW_SIGNS
    ok = lambda l: (2 <= len(l) <= MAX_LEN and not broken(l) and set(l) <= known and solid(l) not in bench_solid
                    and not any(h in bank for h in pieces(l)) and (len(l) < LONG or l not in held))

    found = Counter(c for l in train for c in CODE.findall(l))
    codes = [c for c, n in found.items() if n >= 3 and ok(c)]
    used = set(v2) | set(read(CORPUS / "train_200k.txt")) | set(read(CORPUS / "train_boost_5k.txt"))
    pool = [l for l in dict.fromkeys(train) if l not in used and ok(l) and real_date(l)]
    r.shuffle(pool)
    unused = {k: [l for l in pool if re.search(p, l)] for k, p in UNUSED.items()}

    rare = {c for c, n in Counter("".join(v2)).items() if n < 200}
    summary, samples, seen = Counter(), {k: [] for k in OFFICE}, set(v2)
    out = list(v2)
    for start in (0, HALF):
        new, short = [], Counter()
        for kind, count in OFFICE.items():
            lines = unused.get(kind, [])
            half = len(lines) // 2 if start == 0 else len(lines)  # share them between the two halves
            most = count if kind == "title" else count // 2  # the made-up half has more places, codes and spaces
            got = [lines.pop() for _ in range(min(most, half))]
            summary[kind, "train.txt"] += len(got)
            tries = 0
            while len(got) < count:
                tries += 1
                assert tries < 100 * count, f"cannot make {count} different lines of kind {kind}"
                l = office_line(kind, r, codes)
                if not ok(l) or (l in seen if len(l) >= LONG else short[l] >= SHORT_REPEAT):
                    continue
                seen.add(l)
                short[l] += 1
                got.append(l)
                summary[kind, "made up"] += 1
            new += got
            samples[kind] += got
        r.shuffle(new)
        rows = range(start, start + HALF)
        must = [i for i in rows if any(h in bench_bank for h in pieces(v2[i])) or (len(v2[i]) >= LONG and solid(v2[i]) in bench_solid)]
        plain = [i for i in rows if v2[i] in old and not set(v2[i]) & rare and i not in set(must)]
        for i, l in zip(must + r.sample(plain, len(new) - len(must)), new):
            out[i] = l
        summary["v2 lines too close to the benchmark", ""] += len(must)

    for name, n in (("train_50k_v3", HALF), ("train_100k_v3", 2 * HALF)):
        (CORPUS / f"{name}.txt").write_text("".join(l + "\n" for l in out[:n]), encoding="utf-8")
    print(f"{len(codes)} office codes; {sum(a != b for a, b in zip(v2, out)):,} of {len(out):,} lines swapped")
    for (kind, how), n in summary.items():
        print(f"  {kind} {how:10s}{n:6,d}")
    for kind, got in samples.items():
        print(f"\n{kind}")
        for l in r.sample(got, 10):
            print("   ", l)


if __name__ == "__main__":
    main()
