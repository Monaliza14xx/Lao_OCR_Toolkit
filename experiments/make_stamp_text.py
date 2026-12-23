#!/usr/bin/env python3
"""Extra number and date fields to draw with a stamp (gen_data_from_text.py --preset real-pages-v2).

    python3 experiments/make_stamp_text.py [--count 3000] --avoid FOLDER [FOLDER ...]

Half are "ເລກທີ 026/ປປທ", half "ນະຄອນຫຼວງວຽງຈັນ, ວັນທີ 22/06/18", "05 JUL 2018" or "09 ມັງກອນ 2019", made as in
make_text_v4.py. No line is in train_400k_v4.txt, equals a benchmark label or shares a 30-character piece with one.
Writes data/corpus_lao_eng/train_stamps_<count>.txt.
"""
import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

from make_text_v2 import CORPUS, ROOT, normalize_lao_text, pieces, read
from make_text_v3 import CODE
from make_text_v4 import date, number

sys.path.insert(0, str(ROOT))
from gen_data_from_text import STAMPED_FIELD  # noqa: E402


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
    solid = lambda l: l.replace(" ", "")
    used = {solid(l) for l in bench + read(CORPUS / "train_400k_v4.txt")}
    bank = {h for l in bench for h in pieces(l)}
    codes = sorted(c for c, n in Counter(c for l in read(CORPUS / "train.txt") for c in CODE.findall(l)).items() if n >= 3)
    r, out = random.Random(46), []
    for make, count in ((number, args.count // 2), (date, args.count - args.count // 2)):
        while count:
            l = re.sub(r" ?/ ?", "/", normalize_lao_text(make(r, codes)))
            if STAMPED_FIELD.match(l) and solid(l) not in used and not any(h in bank for h in pieces(l)):
                used.add(solid(l))
                out.append(l)
                count -= 1
    r.shuffle(out)
    path = CORPUS / f"train_stamps_{args.count}.txt"
    path.write_text("".join(l + "\n" for l in out), encoding="utf-8")
    print(f"{path}: {len(out):,} lines, {len(set(out)):,} different, {len(codes)} office codes")


if __name__ == "__main__":
    main()
