#!/usr/bin/env python3
"""How similar are synthetic line pictures to real ones? One score per setting, 0-100%.

    python3 experiments/similarity.py --real crops/laws crops/textbooks --synthetic data/doc_scan data/real_pages

Each picture is resized to 48 px high, as in training, and 15 things are measured on it (letter thickness, ink and paper
colour, noise, margins, tilt ...). The score of one measure is how much of the two histograms overlaps; the last line is
the average. "real~real" compares one half of the real lines with the other half: it is the best score to hope for.

For a fair score, draw the same kind of text as the real lines show. A high score means the pictures look alike; only
training and testing shows if the model reads better. Folders may hold .png and .jpg files.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

H = 48
NAMES = ["letter size", "letter thickness", "ink darkness", "ink evenness", "paper brightness", "paper noise", "edge sharpness",
         "grey pixels", "colour", "side margin", "top/bottom margin", "tilt", "marks at the edge", "space width", "picture height"]


def measure(path):
    """The 15 measures of one picture, or None if it has no clear text."""
    img = cv2.imread(str(path))
    if img is None or min(img.shape[:2]) < 8:
        return None
    height, w = img.shape[0], max(16, round(img.shape[1] * H / img.shape[0]))
    img = cv2.resize(img, (w, H))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ink = g <= cv2.threshold(g.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    if ink.mean() > .5:  # white letters on a colour
        ink = ~ink
    if ink.sum() < 25 or ink.all():
        return None
    paper, dark = float(np.median(g[~ink])), float(np.percentile(g[ink], 20))
    c = max(paper - dark, 1)
    near = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5))) > 0
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 8 / c
    k = np.ones((3, 3))
    edge = cv2.dilate(ink.astype(np.uint8), k) > cv2.erode(ink.astype(np.uint8), k)
    rows = np.where(ink.sum(1) >= .35 * ink.sum(1).max())[0]
    xs, ys = np.where(ink.any(0))[0], np.where(ink.any(1))[0]
    step = np.diff(np.r_[1, ink.any(0)[xs[0]:xs[-1] + 1].astype(int), 1])
    gaps = np.where(step == 1)[0] - np.where(step == -1)[0]
    gaps = gaps[gaps >= 7]
    tilt = np.nan
    if w > 200:
        parts = [(q.mean(), np.average(np.arange(H), weights=ink[:, q].sum(1))) for q in np.array_split(np.arange(w), 8) if ink[:, q].sum() > 40]
        if len(parts) >= 5:
            tilt = abs(np.degrees(np.arctan(np.polyfit(*zip(*parts), 1)[0])))
    return [(rows[-1] - rows[0] + 1) / H, 2 * np.clip((paper - g[near]) / c, 0, 1).sum() / max(grad[near].sum(), 1e-6), dark,
            float(g[ink].std() / c), paper, float(g[~near].std()) if (~near).sum() > 30 else np.nan, np.percentile(grad[edge], 75),
            ((g > dark + .2 * c) & (g < paper - .2 * c)).sum() / ink.sum(), np.percentile(np.ptp(img.astype(int), axis=2), 99),
            (xs[0] + w - 1 - xs[-1]) / 2 / H, (ys[0] + H - 1 - ys[-1]) / 2 / H, tilt, (ink[0].mean() + ink[-1].mean()) * 50,
            float(np.median(gaps)) / H if gaps.size else np.nan, height]


def overlap(a, b):
    """Shared part of two histograms: 1.0 = same, 0.0 = nothing in common."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not len(a) or not len(b):
        return np.nan
    lo, hi = np.percentile(np.r_[a, b], [1, 99])
    if hi - lo < 1e-9:
        return 1.0
    edges = np.linspace(lo, hi, 21)
    share = lambda v: np.histogram(np.clip(v, lo, hi), edges)[0] / len(v)
    return float(np.minimum(share(a), share(b)).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", nargs="+", type=Path, required=True, help="folders with real lines; each kind counts the same")
    ap.add_argument("--synthetic", nargs="+", type=Path, required=True, help="folders with synthetic lines, one per setting")
    ap.add_argument("--limit", type=int, default=1500, help="most pictures to use from one folder")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    r = np.random.default_rng(0)
    with ProcessPoolExecutor(args.workers) as pool:
        def folder(d):
            files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
            files = [files[i] for i in r.permutation(len(files))[:args.limit]]
            rows = [x for x in pool.map(measure, files, chunksize=40) if x]
            if len(rows) < 40:
                ap.error(f"{d}: only {len(rows)} usable pictures; at least 40 are needed")
            return np.array(rows, dtype=float)
        real, syn = [folder(d) for d in args.real], [folder(d) for d in args.synthetic]
    n = min(map(len, real))
    real = r.permutation(np.concatenate([x[:n] for x in real]))
    half = len(real) // 2
    table = np.array([[overlap(real[:half, i], real[half:, i])] + [overlap(real[:, i], s[:, i]) for s in syn] for i in range(len(NAMES))])
    print(f"{len(real)} real lines ({n} from each of {len(args.real)} folders)\n")
    print(f"{'':20s}{'real middle':>12s}{'real~real':>11s}" + "".join(f"{d.name[-14:]:>16s}" for d in args.synthetic))
    for i, name in enumerate(NAMES):
        print(f"{name:20s}{np.nanmedian(real[:, i]):12.2f}{100 * table[i, 0]:10.0f}%" + "".join(f"{100 * v:15.0f}%" for v in table[i, 1:]))
    print(f"{'SIMILARITY':32s}" + f"{100 * np.nanmean(table[:, 0]):10.0f}%" + "".join(f"{100 * v:15.0f}%" for v in np.nanmean(table[:, 1:], axis=0)))


if __name__ == "__main__":
    main()
