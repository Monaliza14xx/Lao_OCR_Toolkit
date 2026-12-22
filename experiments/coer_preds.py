#!/usr/bin/env python3
"""Component error rate (CoER) of saved predictions, for any model.

Reads the LaoOCRBench layout that predict_lines.py writes (GT <id>.gt.txt, prediction
<id>.txt), so CRNN, PP-OCR, OpenThai, Tesseract and VLM outputs all get the same table:

    python3 experiments/coer_preds.py --gt data/test_law \
        --pred data/preds/LaoCRNN-I64K5C16-BiLSTM96-384-50k-r1 data/preds/ppocrv6-tiny-lao-scratch-50k

    python3 experiments/coer_preds.py --gt data/test_law --pred data/preds/*   # every model folder

Text is prepared as eval.py does it (NFC, no zero-width characters, single spaces) and nothing
more: unlike `torch_train.py compare`, ໍ+າ is not merged into ຳ and a trailing . or , still counts,
so CoER follows the same strict rule as eval.py's CER. The alignment and classes are compare's
(laoocr_core align_strings, compute_component_metrics, lao_classes). CoER of a class = (substituted + deleted GT characters
of the class + inserted predicted characters of the class) / GT characters of the class, so it can
pass 100% when a model inserts many characters of a rare class. CER is the corpus CER of eval.py.
A missing prediction file counts as an empty line, as in eval.py.
"""

import argparse
import csv
import glob
import os
import re
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from laoocr_core.lao_classes import LAO_COMPONENT_MAP  # noqa: E402
from laoocr_core.metrics import align_strings, compute_component_metrics  # noqa: E402

# Lao stacking tiers first (top to bottom), then the non-Lao classes
CLASSES = ['tone', 'upper_vowel', 'consonant', 'before_vowel', 'rear_vowel', 'special', 'lower_vowel',
           'lao_number', 'digit', 'latin', 'space', 'symbol']
HEADERS = {'tone': 'Tone', 'upper_vowel': 'Upper vowel', 'consonant': 'Consonant',
           'before_vowel': 'Before vowel', 'rear_vowel': 'After vowel', 'special': 'Sub ລ',
           'lower_vowel': 'Lower vowel', 'lao_number': 'Lao digit', 'digit': '0-9', 'latin': 'Latin',
           'space': 'Space', 'symbol': 'Symbol'}
assert set(CLASSES) == set(LAO_COMPONENT_MAP), 'lao_classes.py changed: update CLASSES'


def normalize(s):
    """eval.py's normalize."""
    s = unicodedata.normalize('NFC', s).replace('\u200b', '').replace('\ufeff', '')
    return re.sub(r'\s+', ' ', s).strip()


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(gt_dir, pred_dir):
    ids = sorted(os.path.basename(p)[:-7] for p in glob.glob(os.path.join(gt_dir, '*.gt.txt')))
    stats = {c: [0, 0] for c in CLASSES + ['other']}       # class -> [errors, GT characters]
    edits = chars = missing = 0
    for i in ids:
        with open(os.path.join(gt_dir, i + '.gt.txt'), encoding='utf-8') as f:
            ref = normalize(f.read())
        path = os.path.join(pred_dir, i + '.txt')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                hyp = normalize(f.read())
        else:
            hyp, missing = '', missing + 1
        edits += levenshtein(ref, hyp)
        chars += len(ref)
        # lists, not strings: align_strings would otherwise normalize them (merge ໍ+າ, drop trailing . ,)
        for c, s in compute_component_metrics(align_strings(list(hyp), list(ref))).items():
            stats[c][0] += s['errors']
            stats[c][1] += s['total']
    return len(ids), missing, edits / max(chars, 1), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt', required=True, help='Folder with <id>.gt.txt (and the line images)')
    ap.add_argument('--pred', nargs='+', required=True, help='Prediction folders, one per model (<id>.txt)')
    ap.add_argument('--csv', default='', help='Also write the table to this CSV file')
    args = ap.parse_args()

    rows = []
    for d in args.pred:
        if not os.path.isdir(d):
            print(f'  skip {d}: not a folder')
            continue
        n, missing, cer, stats = score(args.gt, d)
        if missing == n:
            print(f'  skip {d}: no prediction files for these lines')
            continue
        if missing:
            print(f'  note {os.path.basename(d)}: {missing}/{n} lines have no prediction (counted as empty)')
        rows.append((os.path.basename(os.path.normpath(d)), cer, stats))
    if not rows:
        return 1

    cols = [c for c in CLASSES if rows[0][2][c][1] > 0]      # classes present in the GT
    print(f'\nCoER on {args.gt} ({n} lines), %. CER = corpus CER as eval.py.\n')
    print('| Model | CER | ' + ' | '.join(HEADERS[c] for c in cols) + ' |')
    print('|---|---:|' + '---:|' * len(cols))
    print('| *GT characters* | | ' + ' | '.join(f'*{rows[0][2][c][1]:,}*' for c in cols) + ' |')
    for name, cer, stats in rows:
        print(f'| {name} | {100 * cer:.2f} | '
              + ' | '.join(f'{100 * stats[c][0] / stats[c][1]:.2f}' for c in cols) + ' |')

    if args.csv:
        with open(args.csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['model', 'cer'] + cols + [f'{c}_errors' for c in cols] + [f'{c}_gt_chars' for c in cols])
            for name, cer, stats in rows:
                w.writerow([name, f'{cer:.6f}'] + [f'{stats[c][0] / stats[c][1]:.6f}' for c in cols]
                           + [stats[c][0] for c in cols] + [stats[c][1] for c in cols])
        print(f'\n  saved {args.csv}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
