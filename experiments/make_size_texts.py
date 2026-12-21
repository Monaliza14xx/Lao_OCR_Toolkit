#!/usr/bin/env python3
"""Training and evaluation texts for the 50k / 100k / 200k image experiment.

    python3 experiments/make_size_texts.py

Reads data/corpus_lao_eng/{train,val,test}.txt (from build_lao_eng_corpus.py) and the old
thesis texts, and writes in data/corpus_lao_eng/:

  train_50k.txt, train_100k.txt, train_200k.txt   nested: the 50k file is the first 50,000 lines of the 200k file
  val_10k.txt        10,000 lines to pick the best checkpoint
  test_novel.txt     test lines that share no 30-character piece with any training line
  test_old_style.txt old thesis test lines that the old model never trained on

Every long line (20+ characters) is used once. Short lines such as page numbers repeat on purpose.
Nothing in val or test is in the old training text, and nothing in train is in the old test text,
so the old and the new model can be scored on the same lines.
"""

import argparse
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus_lao_eng"
OLD = Path.home() / "Downloads" / "txt" / "final"
PIECE = 30      # characters (spaces ignored) that count as "the same text"
LONG = 20       # shorter lines may repeat
SIZES = (50_000, 100_000, 200_000)


def read(path):
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def squeeze(text):
    return re.sub(r"\s+", "", text)


def pieces(text):
    s = squeeze(text)
    return [hash(s[i:i + PIECE]) for i in range(len(s) - PIECE + 1)]


def once(lines):
    """Drop repeats of long lines; keep order."""
    seen, out = set(), []
    for l in lines:
        if len(l) >= LONG:
            if l in seen:
                continue
            seen.add(l)
        out.append(l)
    return out


def novel(candidates, train, old_train):
    """Candidates that are not in the old training text and share no piece with the training text."""
    candidates = [l for l in once(candidates) if l not in old_train]
    bank = {h for l in candidates for h in pieces(l)}
    hit = set()
    for l in train:
        hit.update(h for h in pieces(l) if h in bank)
    exact = {l for l in train if len(l) >= LONG}
    return [l for l in candidates if l not in exact and not any(h in hit for h in pieces(l))]


def describe(name, lines):
    n = len(lines)
    latin = sum(1 for l in lines if not re.search(r"[\u0E80-\u0EFF]", l))
    digits = sum(1 for l in lines if re.search(r"[0-9\u0ED0-\u0ED9]", l))
    print(f"{name:20s} {n:8,d} lines  avg {sum(map(len, lines)) / n:5.1f} chars  "
          f"no Lao {100 * latin / n:4.1f}%  with digits {100 * digits / n:4.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old_dir", type=Path, default=OLD, help="folder with the old train_corpus.txt and test_corpus.txt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    train, val, test = (read(CORPUS / f"{n}.txt") for n in ("train", "val", "test"))
    old_train, old_test = read(args.old_dir / "train_corpus.txt"), read(args.old_dir / "test_corpus.txt")
    old_train_set, old_test_set = set(old_train), set(old_test)

    train_new = once([l for l in train if l not in old_test_set])
    if len(train_new) < SIZES[-1]:
        raise SystemExit(f"Only {len(train_new)} usable training lines, need {SIZES[-1]}")
    for size in SIZES:  # train.txt is already shuffled, so every prefix has the same mix
        (CORPUS / f"train_{size // 1000}k.txt").write_text("".join(l + "\n" for l in train_new[:size]), encoding="utf-8")

    val_ok = novel(val, train, old_train_set)
    test_ok = novel(test, train, old_train_set)
    rng.shuffle(val_ok)
    rng.shuffle(test_ok)
    val_ok = val_ok[:10_000]
    old_style = [l for l in old_test if l not in old_train_set]
    for name, lines in (("val_10k", val_ok), ("test_novel", test_ok), ("test_old_style", old_style)):
        (CORPUS / f"{name}.txt").write_text("".join(l + "\n" for l in lines), encoding="utf-8")

    print(f"dropped: {len(train) - len(train_new):,} from train (old test text or repeats), "
          f"val {len(val):,} -> {len(val_ok):,}, test {len(test):,} -> {len(test_ok):,}, "
          f"old test {len(old_test):,} -> {len(old_style):,}\n")
    for size in SIZES:
        describe(f"train_{size // 1000}k", train_new[:size])
    describe("val_10k", val_ok)
    describe("test_novel", test_ok)
    describe("test_old_style", old_style)

    # Check what was written, from the files themselves.
    files = {n: read(CORPUS / f"{n}.txt") for n in ("train_200k", "train_100k", "train_50k", "val_10k", "test_novel", "test_old_style")}
    assert files["train_200k"][:100_000] == files["train_100k"] and files["train_100k"][:50_000] == files["train_50k"]
    train_all = set(files["train_200k"])
    full = read(CORPUS / "train.txt")
    assert not (set(files["val_10k"]) | set(files["test_novel"])) & {l for l in full if len(l) >= LONG}
    for name in ("val_10k", "test_novel", "test_old_style"):
        assert not set(files[name]) & old_train_set, name
    assert not train_all & old_test_set
    print("\nchecks passed: nested train files, no long line shared by train and val/test, "
          "no val/test line in the old training text, no train line in the old test text")


if __name__ == "__main__":
    main()
