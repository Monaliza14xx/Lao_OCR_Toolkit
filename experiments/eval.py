#!/usr/bin/env python3
"""LaoOCRBench evaluation (pure stdlib).

Usage:
  python eval.py --gt data/pilot/lao-real-documents-v2 --pred preds_dir [--seed 0]
GT: <id>.gt.txt ; predictions: <id>.txt (same ids). Missing prediction = empty string.

Metrics: CER (NFC-normalized chars), GER (Lao grapheme-cluster error rate),
         95% bootstrap CIs (resampling lines), corpus-level (sum edits / sum ref length).
"""
import argparse, glob, os, random, re, sys, unicodedata

COMBINING = set(range(0x0EB1, 0x0EB2)) | set(range(0x0EB3, 0x0EBD)) | set(range(0x0EC8, 0x0ECE))  # 0EB3 (ຳ) stacks with tone marks
LEADING = set("ເແໂໃໄ")


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\u200b", "").replace("\ufeff", "")  # zero-width space / BOM
    s = re.sub(r"\s+", " ", s).strip()
    return s


def graphemes(s: str):
    """Lao cluster: [leading vowel] + base + combining marks; other chars alone."""
    out, i, n = [], 0, len(s)
    while i < n:
        j = i
        if s[j] in LEADING and j + 1 < n:
            j += 1
        j += 1
        while j < n and ord(s[j]) in COMBINING:
            j += 1
        out.append(s[i:j])
        i = j
    return out


def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def bootstrap_ci(pairs, n=1000, seed=0):
    """pairs: list of (edits, reflen). Returns 95% CI of corpus rate."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        d = sum(e for e, _ in s)
        r = sum(l for _, l in s)
        vals.append(d / r if r else 0.0)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def evaluate(gt_dir, pred_dir, seed=0):
    ids = sorted(os.path.basename(p)[:-7] for p in glob.glob(os.path.join(gt_dir, "*.gt.txt")))
    cer, ger, rows = [], [], []
    for i in ids:
        ref = normalize(open(os.path.join(gt_dir, i + ".gt.txt"), encoding="utf-8").read())
        pp = os.path.join(pred_dir, i + ".txt")
        hyp = normalize(open(pp, encoding="utf-8").read()) if os.path.exists(pp) else ""
        ce, ge = edit_distance(ref, hyp), edit_distance(graphemes(ref), graphemes(hyp))
        cer.append((ce, len(ref)))
        ger.append((ge, len(graphemes(ref))))
        rows.append((i, ce / max(len(ref), 1), ge / max(len(graphemes(ref)), 1)))
    res = {}
    for name, p in (("CER", cer), ("GER", ger)):
        r = sum(l for _, l in p)
        res[name] = (sum(e for e, _ in p) / r if r else 0.0, *bootstrap_ci(p, seed=seed))
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-line", action="store_true")
    a = ap.parse_args()
    res, rows = evaluate(a.gt, a.pred, a.seed)
    print(f"lines: {len(rows)}")
    for k, (m, lo, hi) in res.items():
        print(f"{k}: {100*m:.2f}%  [95% CI {100*lo:.2f}, {100*hi:.2f}]")
    if a.per_line:
        for i, c, g in sorted(rows, key=lambda x: -x[1]):
            print(f"{i}\tCER={100*c:.1f}\tGER={100*g:.1f}")


if __name__ == "__main__":
    sys.exit(main())
