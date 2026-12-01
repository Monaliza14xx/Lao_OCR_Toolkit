"""Where do the real-scan errors come from?

Decodes every test line with several trained models and answers four questions before any new
architecture experiment:

  1. Which character classes carry the errors (all errors, not just stacked marks)?
  2. Are the stacked-mark errors the SAME across models (input / data / ground-truth problem)
     or different (training noise)?
  3. Are they missed marks (deletion), wrong marks (substitution) or extra marks (insertion)?
  4. Are they concentrated in a few lines, and do those lines differ (crop margin, height)?

Usage (from the repo root, models in data/<name>/<name>_best.pt):
    python3 experiments/error_analysis.py --test_dir data/lao-real-documents \
        --models LaoCRNN-I64K5C16-r2 LaoCRNN-I64K5C16-r3 ... --out_dir data/error-analysis
Writes errors.csv, lines.csv, predictions.csv and worst_lines.md (with line images) to --out_dir.
"""
import argparse
import csv
import glob
import os
import re
import shutil
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laoocr_core.model import build_model  # noqa: E402
from laoocr_core.recognize import recognize_line  # noqa: E402
from laoocr_core.metrics import align_strings, normalize_lao_text  # noqa: E402
from laoocr_core.lao_classes import get_component_type, split_clusters  # noqa: E402

STACK = ('tone', 'upper_vowel', 'lower_vowel')
SHORT = {'tone': 'tone', 'upper_vowel': 'upper', 'lower_vowel': 'lower'}


def load_pairs(test_dir):
    pairs = []
    for gt_f in sorted(glob.glob(os.path.join(test_dir, '**', '*.gt.txt'), recursive=True)):
        base = gt_f[:-len('.gt.txt')]
        img = next((base + e for e in ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bin.png')
                    if os.path.exists(base + e)), None)
        truth = open(gt_f, encoding='utf-8').read().strip()
        if img and truth:
            pairs.append((img, truth))
    return pairs


def load_model(name, root, device):
    for suffix in ('_best.pt', '_final.pt'):
        path = os.path.join(root, name, name + suffix)
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=device, weights_only=False)
            spec = ckpt['net_spec'].replace('###', str(ckpt['num_classes']))
            model = build_model(spec, ckpt['num_classes']).to(device)
            model.load_state_dict(ckpt['model_state_dict'])
            model.eval()
            m = re.match(r'\[?\d+,(\d+),', ckpt['net_spec'])
            inv = {v: k for k, v in ckpt['charset'].items()}
            return model, int(m.group(1)) if m else 48, inv
    sys.exit(f'No checkpoint for {name} under {root}/{name}/')


def image_stats(path):
    """Height, white rows above / below the ink, as px and as a share of the height."""
    arr = np.asarray(Image.open(path).convert('L'), dtype=np.float32)
    h = arr.shape[0]
    thr = (arr.min() + arr.max()) / 2
    rows = np.where((arr < thr).sum(axis=1) >= 2)[0]
    top, bottom = (int(rows[0]), int(h - 1 - rows[-1])) if len(rows) else (h, h)
    return {'height': h, 'top_px': top, 'bottom_px': bottom,
            'top_rel': round(top / h, 3), 'bottom_rel': round(bottom / h, 3)}


def edits_with_pos(pred, truth):
    """align_strings edits, each with the ground-truth index it belongs to (insertions: the next one)."""
    out, j = [], 0
    for op, p, t in align_strings(pred, truth):
        out.append((op, p, t, j))
        if op != 'ins':
            j += 1
    return out


def cluster_at(truth_norm):
    """Ground-truth index -> the cluster (consonant + its marks) it is part of."""
    idx = []
    for cl in split_clusters(truth_norm):
        idx += [cl] * len(cl)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_dir', required=True)
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--ckpt_root', default='data')
    ap.add_argument('--out_dir', default='data/error-analysis')
    ap.add_argument('--beam_width', type=int, default=0)
    ap.add_argument('--worst', type=int, default=12, help='lines shown in worst_lines.md')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pairs = load_pairs(args.test_dir)
    if not pairs:
        sys.exit(f'No image + .gt.txt pairs in {args.test_dir}')
    os.makedirs(os.path.join(args.out_dir, 'img'), exist_ok=True)
    names = [os.path.basename(p[0]) for p in pairs]
    truths = [normalize_lao_text(t) for _, t in pairs]
    gt_class_total = Counter(get_component_type(c) for t in truths for c in t)

    preds = defaultdict(dict)       # model -> line -> prediction
    errors = []                     # one row per edit that is not a match
    charset_gaps = {}
    for name in args.models:
        model, h, inv = load_model(name, args.ckpt_root, device)
        outputs = set(''.join(inv.values()))
        charset_gaps[name] = sorted({c for t in truths for c in t} - outputs)
        for li, (img, _) in enumerate(pairs):
            pred = recognize_line(model, Image.open(img).convert('L'), h, device, inv, args.beam_width)
            preds[name][li] = pred
            clusters = cluster_at(truths[li])
            for op, p, t, j in edits_with_pos(pred, truths[li]):
                if op == 'mat':
                    continue
                cls = get_component_type(p if op == 'ins' else t)
                errors.append({'model': name, 'line': li, 'file': names[li], 'gt_pos': j, 'op': op,
                               'gt': t, 'pred': p, 'class': cls,
                               'unseen': op != 'ins' and t not in outputs,
                               'cluster': clusters[j] if j < len(clusters) else ''})
        del model

    n_models = len(args.models)
    stats = [image_stats(img) for img, _ in pairs]

    # ---------- 1. Where the errors are, by class ----------
    print(f'\n{len(pairs)} lines, {sum(map(len, truths))} characters, {n_models} models, '
          f'{"greedy" if args.beam_width <= 1 else f"beam {args.beam_width}"} decoding')
    print('\n1. Errors per class (mean over models; S = wrong, D = missed, I = extra)')
    print(f'   {"class":<13}{"in GT":>7}{"errors":>9}{"share":>8}{"S":>7}{"D":>7}{"I":>7}')
    by_cls = defaultdict(Counter)
    for e in errors:
        by_cls[e['class']][e['op']] += 1
    total_err = len(errors)
    for cls in sorted(by_cls, key=lambda c: -sum(by_cls[c].values())):
        c = by_cls[cls]
        tot = sum(c.values())
        print(f'   {cls:<13}{gt_class_total.get(cls, 0):>7}{tot / n_models:>9.1f}{tot / total_err:>8.1%}'
              f'{c["sub"] / n_models:>7.1f}{c["del"] / n_models:>7.1f}{c["ins"] / n_models:>7.1f}')
    unseen = sum(e['unseen'] for e in errors)
    print(f'   Errors on ground-truth characters the model cannot output at all: {unseen / n_models:.1f} per model')
    for name, gap in charset_gaps.items():
        if gap:
            print(f'     {name}: missing from its charset: {" ".join(gap)}')
            break

    # ---------- 2. Same error in every model? ----------
    print('\n2. Stacked-mark errors: how many of the models make the same error')
    print('   (same line, same ground-truth position, same kind)')
    events = defaultdict(set)
    for e in errors:
        if e['class'] in STACK:
            key = (e['line'], e['gt_pos'], e['op'] if e['op'] == 'ins' else 'sd', e['class'])
            events[key].add(e['model'])
    print(f'   {"class":<8}{"events":>8}{"all models":>13}{"half or more":>15}{"one model":>12}')
    for cls in STACK:
        ks = [k for k in events if k[3] == cls]
        allm = sum(len(events[k]) == n_models for k in ks)
        half = sum(n_models / 2 <= len(events[k]) < n_models for k in ks)
        one = sum(len(events[k]) == 1 for k in ks)
        print(f'   {SHORT[cls]:<8}{len(ks):>8}{allm:>13}{half:>15}{one:>12}')
    print('   "all models": the error does not depend on the architecture -> look at the image or the label.')
    print('   "one model": training noise.')

    # ---------- 3. What kind of stacked-mark errors ----------
    print('\n3. Stacked-mark errors in detail (summed over models)')
    for cls in STACK:
        es = [e for e in errors if e['class'] == cls]
        if not es:
            continue
        ops = Counter(e['op'] for e in es)
        subs = Counter(f"{e['gt']}→{e['pred']}" for e in es if e['op'] == 'sub').most_common(5)
        dels = Counter(e['gt'] for e in es if e['op'] == 'del').most_common(4)
        ins = Counter(e['pred'] for e in es if e['op'] == 'ins').most_common(4)
        print(f'   {SHORT[cls]}: missed {ops["del"]}, wrong {ops["sub"]}, extra {ops["ins"]}')
        if subs:
            print('     wrong:  ' + ', '.join(f'{k} ×{v}' for k, v in subs))
        if dels:
            print('     missed: ' + ', '.join(f'{k} ×{v}' for k, v in dels))
        if ins:
            print('     extra:  ' + ', '.join(f'{k} ×{v}' for k, v in ins))
    # tone + upper vowel swapped inside one cluster = an order error, not a vision error
    order = 0
    for name in args.models:
        for li in range(len(pairs)):
            gp = split_clusters(truths[li])
            pp = split_clusters(normalize_lao_text(preds[name][li]))
            gs = Counter(c for c in gp if len(c) > 2)
            ps = Counter(c for c in pp if len(c) > 2)
            for cl in gs:
                swapped = cl[0] + cl[1:][::-1]
                if ps.get(swapped) and not ps.get(cl):
                    order += 1
    print(f'   Clusters with the right marks in the wrong order: {order} (summed over models)')

    # ---------- 4. Per line ----------
    per_line = defaultdict(Counter)
    for e in errors:
        per_line[e['line']][e['class'] if e['class'] in STACK else 'other'] += 1
        per_line[e['line']]['all'] += 1
    stack_err = {li: sum(per_line[li][c] for c in STACK) / n_models for li in range(len(pairs))}
    order_l = sorted(range(len(pairs)), key=lambda li: -stack_err[li])
    tot_stack = sum(stack_err.values()) or 1
    k = max(1, len(pairs) // 10)
    print(f'\n4. Lines: the worst {k} lines ({k / len(pairs):.0%} of lines) hold '
          f'{sum(stack_err[li] for li in order_l[:k]) / tot_stack:.0%} of the stacked-mark errors')
    tone_l = np.array([per_line[li]['tone'] / n_models for li in range(len(pairs))])
    for key in ('top_px', 'top_rel', 'height'):
        x = np.array([s[key] for s in stats], dtype=float)
        if x.std() > 0 and tone_l.std() > 0:
            r = np.corrcoef(x, tone_l)[0, 1]
            print(f'   correlation of tone errors per line with {key:<8}: r = {r:+.2f}')
    tight = [li for li in range(len(pairs)) if stats[li]['top_px'] <= 1]
    if tight:
        rest = [li for li in range(len(pairs)) if li not in tight]
        mean = lambda ls: np.mean([tone_l[li] for li in ls]) if ls else 0
        print(f'   lines whose ink touches the top edge (≤1 px): {len(tight)}; '
              f'tone errors per line {mean(tight):.2f} vs {mean(rest):.2f} for the other lines')

    # ---------- files ----------
    with open(os.path.join(args.out_dir, 'errors.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(errors[0]) if errors else ['model'])
        w.writeheader()
        w.writerows(errors)
    with open(os.path.join(args.out_dir, 'lines.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['line', 'file', 'chars', 'height', 'top_px', 'bottom_px', 'top_rel', 'bottom_rel']
                   + [f'{c}_err_per_model' for c in STACK] + ['all_err_per_model'])
        for li in range(len(pairs)):
            s = stats[li]
            w.writerow([li, names[li], len(truths[li]), s['height'], s['top_px'], s['bottom_px'],
                        s['top_rel'], s['bottom_rel']]
                       + [round(per_line[li][c] / n_models, 2) for c in STACK]
                       + [round(per_line[li]['all'] / n_models, 2)])
    with open(os.path.join(args.out_dir, 'predictions.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['line', 'file', 'ground_truth'] + args.models)
        for li in range(len(pairs)):
            w.writerow([li, names[li], truths[li]] + [preds[m][li] for m in args.models])
    with open(os.path.join(args.out_dir, 'worst_lines.md'), 'w', encoding='utf-8') as f:
        f.write('# Lines with the most stacked-mark errors\n\n'
                '"All models fail on" lists the stacked-mark errors that every model makes.\n\n')
        for li in order_l[:args.worst]:
            ext = os.path.splitext(pairs[li][0])[1]
            dst = f'img/line{li:03d}{ext}'
            shutil.copy(pairs[li][0], os.path.join(args.out_dir, dst))
            s = stats[li]
            f.write(f'## Line {li}: {names[li]}\n\n![]({dst})\n\n'
                    f'height {s["height"]} px, white above the ink {s["top_px"]} px, below {s["bottom_px"]} px; '
                    f'stacked-mark errors per model {stack_err[li]:.1f}\n\n')
            shared = [k for k in events if k[0] == li and len(events[k]) == n_models]
            if shared:
                cl = cluster_at(truths[li])
                f.write('All models fail on: ' + ', '.join(
                    f'{SHORT[k[3]]} in "{cl[k[1]] if k[1] < len(cl) else "end"}" '
                    f'({"extra" if k[2] == "ins" else "missed/wrong"})' for k in shared) + '\n\n')
            f.write(f'| | text |\n|---|---|\n| ground truth | {truths[li]} |\n')
            for m in args.models:
                f.write(f'| {m} | {preds[m][li]} |\n')
            f.write('\n')
    print(f'\nWrote errors.csv, lines.csv, predictions.csv, worst_lines.md to {args.out_dir}')


if __name__ == '__main__':
    main()
