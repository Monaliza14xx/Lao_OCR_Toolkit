#!/usr/bin/env python3
"""Learn a Thai-letter -> Lao-letter map from a Thai OCR model's readings of Lao lines.

A Thai recognizer reads Lao text as the Thai letters that look most alike (ສ -> ส, ປ -> ป,
ໄ -> ๓, ...). This script lines up its predictions with the Lao ground truth, counts which Lao
letter stands under each Thai letter, and keeps the most frequent one. The alignment is repeated
with the map applied, so matched letters anchor the next pass.

Learn it on development lines only (never on the test lines you report):

    python3 experiments/learn_char_map.py --gt dev_law --pred preds_dev/openthai --out thai_to_lao.json

Only Thai-block characters (U+0E00-U+0E7F) are mapped; spaces, Latin letters, digits and
punctuation pass through unchanged.
"""

import argparse
import collections
import json
import os
import sys
import unicodedata


def is_thai(c):
    return '\u0e00' <= c <= '\u0e7f'


def align(ref, hyp, cmap):
    """(ref char, hyp char) pairs of a minimum-edit alignment; a hyp char matches if cmap maps it to ref."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = cmap.get(hyp[j - 1], hyp[j - 1]) == ref[i - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (0 if same else 1))
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        same = cmap.get(hyp[j - 1], hyp[j - 1]) == ref[i - 1]
        if d[i][j] == d[i - 1][j - 1] + (0 if same else 1):
            pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs


def learn(lines, passes=3, min_count=2):
    cmap = {}
    for _ in range(passes):
        counts = collections.defaultdict(collections.Counter)
        for ref, hyp in lines:
            for r, h in align(ref, hyp, cmap):
                if is_thai(h):
                    counts[h][r] += 1
        cmap = {h: c.most_common(1)[0][0] for h, c in counts.items() if c.most_common(1)[0][1] >= min_count}
    return cmap, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt', required=True, help='Folder with <id>.gt.txt (development lines)')
    ap.add_argument('--pred', required=True, help='Folder with <id>.txt from the Thai model')
    ap.add_argument('--out', required=True, help='JSON map to write')
    ap.add_argument('--min_count', type=int, default=2, help='Pairs a Thai letter needs to get a mapping (default 2)')
    args = ap.parse_args()

    lines = []
    for f in sorted(os.listdir(args.pred)):
        gt = os.path.join(args.gt, f[:-4] + '.gt.txt')
        if f.endswith('.txt') and os.path.exists(gt):
            ref = unicodedata.normalize('NFC', open(gt, encoding='utf-8').read().strip())
            hyp = unicodedata.normalize('NFC', open(os.path.join(args.pred, f), encoding='utf-8').read().strip())
            lines.append((ref, hyp))
    if not lines:
        sys.exit('No prediction / ground-truth pairs found')

    cmap, counts = learn(lines, min_count=args.min_count)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(dict(sorted(cmap.items())), fh, ensure_ascii=False, indent=1)
    print(f'{len(lines)} lines, {len(cmap)} Thai letters mapped -> {args.out}')
    for h in sorted(cmap):
        c = counts[h]
        total = sum(c.values())
        print(f'  {h} U+{ord(h):04X} -> {cmap[h]!r:6} {c[cmap[h]]:5d}/{total:<5d} ({100 * c[cmap[h]] / total:.0f}%)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
