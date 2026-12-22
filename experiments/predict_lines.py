#!/usr/bin/env python3
"""Read a folder of line images with trained PyTorch models and save one <id>.txt per line.

The output matches the LaoOCRBench layout (GT <id>.gt.txt, prediction <id>.txt), so CRNN
models, Tesseract and open-weight models can all be scored by the same eval.py:

    python3 experiments/predict_lines.py --images data/lao-eng/test_law \
        --models LaoCRNN-I64K5C16-BiLSTM96-384 LaoCRNN-I64K5C16-BiLSTM96-384-50k-r1 \
        --out preds --eval /content/LaoOCRBench/eval.py

Each model reads with the same code as `torch_train.py compare` (recognize_line): greedy
decoding unless --beam_width is given. Predictions go to <out>/<model>/.
"""

import argparse
import os
import re
import subprocess
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laoocr_core.model import build_model  # noqa: E402
from laoocr_core.recognize import load_lm, make_decoder, recognize_line  # noqa: E402

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')


def find_checkpoint(name):
    """A .pt path as given, else data/<name>/<name>_best.pt, else _final.pt."""
    if name.endswith('.pt'):
        return name
    for kind in ('best', 'final'):
        path = f'data/{name}/{name}_{kind}.pt'
        if os.path.exists(path):
            return path
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', required=True, help='Folder of line images (+ .gt.txt)')
    ap.add_argument('--models', nargs='+', required=True, help='Model names (data/<name>/) or .pt files')
    ap.add_argument('--out', default='preds', help='Predictions go to <out>/<model>/ (default: preds)')
    ap.add_argument('--beam_width', type=int, default=0, help='0 = greedy (default), N > 1 = beam search')
    ap.add_argument('--wordlist', default='', help='Beam search: word list for DAWG scoring')
    ap.add_argument('--lm_corpus', default='', help='Beam search: text file or .gt.txt folder for an n-gram LM')
    ap.add_argument('--lm_weight', type=float, default=0.5)
    ap.add_argument('--eval', default='', metavar='EVAL_PY', help="Score each model with LaoOCRBench's eval.py")
    args = ap.parse_args()

    images = sorted(f for f in os.listdir(args.images) if f.lower().endswith(IMAGE_EXTS))
    if not images:
        sys.exit(f'No images in {args.images}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lm = load_lm(args.lm_corpus) if args.beam_width > 1 else None

    for name in args.models:
        ckpt_path = find_checkpoint(name)
        if not ckpt_path or not os.path.exists(ckpt_path):
            print(f'  [skip] {name}: no checkpoint found', flush=True)
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_model(ckpt['net_spec'].replace('###', str(ckpt['num_classes'])), ckpt['num_classes']).to(device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        inv_charset = {v: k for k, v in ckpt['charset'].items()}
        decoder, method = make_decoder(inv_charset, args.beam_width, args.wordlist, lm, args.lm_weight)
        m = re.match(r'\[?\d+,(\d+),', ckpt.get('net_spec', ''))
        target_h = int(m.group(1)) if m else 48

        tag = os.path.basename(name)[:-3] if name.endswith('.pt') else name
        out_dir = os.path.join(args.out, tag)
        os.makedirs(out_dir, exist_ok=True)
        print(f'\n  {tag}: {len(images)} lines, {method}, {os.path.basename(ckpt_path)} -> {out_dir}', flush=True)
        for f in images:
            pil = Image.open(os.path.join(args.images, f)).convert('L')
            text = recognize_line(model, pil, target_h, device, inv_charset, args.beam_width, decoder)
            with open(os.path.join(out_dir, os.path.splitext(f)[0] + '.txt'), 'w', encoding='utf-8') as fh:
                fh.write(text)
        if args.eval:
            subprocess.run([sys.executable, args.eval, '--gt', args.images, '--pred', out_dir], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
