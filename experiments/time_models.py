#!/usr/bin/env python3
"""Reading speed of each model on the same line images, on CPU.

    python3 experiments/time_models.py --images data/test_law \
        --models LaoCRNN-I64K5C16-BiLSTM96-384-50k-r1 \
        --ppocr models/ppocrv6-tiny-lao-scratch-50k \
        --openthai models/ppocrv6-tiny-thai --char_map thai --tesseract lao

Every model reads every line once, one line at a time (as an offline user would), after a
5-line warm-up; loading the model is not timed. The GPU is hidden so all models run on the same
CPU with their default thread settings (all cores). Models are read with predict_lines.py's code,
so the timed work is what eval.py scored: image loading + preparation + model + CTC decoding.

--tesseract LANG times the tesseract command on a list of all images in one run (--psm 7, as
scored), so its start-up is paid once, not per line.
Prints ms per line (mean and median), lines per second and model file size.
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''          # before torch is imported: CPU only, for every model

import argparse  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_lines import IMAGE_EXTS, THAI_TO_LAO, crnn_reader, find_checkpoint, ppocr_reader  # noqa: E402

WARMUP = 5


def size_mb(path):
    return os.path.getsize(path) / 1e6 if path and os.path.exists(path) else float('nan')


def time_reader(read, paths):
    for p in paths[:WARMUP]:
        read(p)
    times = []
    for p in paths:
        t0 = time.perf_counter()
        read(p)
        times.append(time.perf_counter() - t0)
    return times


def cpu_name():
    try:
        if platform.system() == 'Linux':
            for line in open('/proc/cpuinfo'):
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
        if platform.system() == 'Darwin':
            return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                  capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return platform.processor() or 'unknown CPU'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', required=True, help='Folder of line images')
    ap.add_argument('--models', nargs='*', default=[], help='CRNN model names (data/<name>/) or .pt files')
    ap.add_argument('--ppocr', nargs='*', default=[], help='PP-OCR model dirs (rec.onnx + rec_dict.txt)')
    ap.add_argument('--openthai', nargs='*', default=[], help='OpenThai model dirs')
    ap.add_argument('--char_map', default='', help='--openthai: "thai" = Thai letters -> Lao letters')
    ap.add_argument('--tesseract', default='', metavar='LANG', help='Also time tesseract -l LANG --psm 7')
    args = ap.parse_args()
    args.beam_width, args.wordlist, args.lm_weight = 0, '', 0.5      # greedy, as scored

    paths = sorted(os.path.join(args.images, f) for f in os.listdir(args.images) if f.lower().endswith(IMAGE_EXTS))
    if not paths:
        sys.exit(f'No images in {args.images}')
    char_map = THAI_TO_LAO if args.char_map == 'thai' else None

    jobs = [(m, lambda m=m: crnn_reader(m, args, None), find_checkpoint(m)) for m in args.models]
    jobs += [(os.path.basename(os.path.normpath(d)), lambda d=d: ppocr_reader(d), os.path.join(d, 'rec.onnx'))
             for d in args.ppocr]
    jobs += [(os.path.basename(os.path.normpath(d)) + ('-map' if char_map else ''),
              lambda d=d: ppocr_reader(d, openthai=True, char_map=char_map), os.path.join(d, 'rec.onnx'))
             for d in args.openthai]

    print(f'  {len(paths)} lines from {args.images}; CPU: {cpu_name()} ({os.cpu_count()} cores)\n', flush=True)
    rows = []
    for name, make, file in jobs:
        reader = make()
        if reader is None:
            print(f'  [skip] {name}: no model found')
            continue
        print(f'  timing {name} ...', flush=True)
        t = time_reader(reader[1], paths)
        rows.append((name, 1000 * statistics.mean(t), 1000 * statistics.median(t), len(t) / sum(t), size_mb(file)))

    if args.tesseract:
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write('\n'.join(paths) + '\n')
        cmd = ['tesseract', f.name, 'stdout', '-l', args.tesseract, '--psm', '7']
        print(f'  timing tesseract -l {args.tesseract} ...', flush=True)
        try:
            subprocess.run(cmd, capture_output=True, check=True)       # warm-up (disk cache)
            t0 = time.perf_counter()
            subprocess.run(cmd, capture_output=True, check=True)
            total = time.perf_counter() - t0
            rows.append((f'tesseract-{args.tesseract}', 1000 * total / len(paths), float('nan'),
                         len(paths) / total, float('nan')))
        except (OSError, subprocess.CalledProcessError) as e:
            print(f'  [skip] tesseract: {e}')
        os.unlink(f.name)

    print('\n| Model | ms / line (mean) | ms / line (median) | lines / s | model file (MB) |')
    print('|---|---:|---:|---:|---:|')
    for name, mean, med, lps, mb in sorted(rows, key=lambda r: r[1]):
        fmt = lambda v, s: '—' if v != v else s.format(v)  # noqa: E731  (nan -> —)
        print(f'| {name} | {mean:.1f} | {fmt(med, "{:.1f}")} | {lps:.1f} | {fmt(mb, "{:.1f}")} |')
    return 0


if __name__ == '__main__':
    sys.exit(main())
