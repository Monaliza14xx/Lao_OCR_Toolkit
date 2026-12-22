#!/usr/bin/env python3
"""Read a folder of line images with trained models and save one <id>.txt per line.

The output matches the LaoOCRBench layout (GT <id>.gt.txt, prediction <id>.txt), so CRNN
models, PP-OCR models, Tesseract and open-weight models can all be scored by the same eval.py:

    python3 experiments/predict_lines.py --images data/lao-eng/test_law \
        --models LaoCRNN-I64K5C16-BiLSTM96-384 LaoCRNN-I64K5C16-BiLSTM96-384-50k-r1 \
        --ppocr models/ppocrv6-lao-scratch models/ppocrv6-lao-official \
        --out preds --eval /content/LaoOCRBench/eval.py

--models: PyTorch CRNN models (data/<name>/ or a .pt file), read with the same code as
`torch_train.py compare` (recognize_line); greedy unless --beam_width is given.
--ppocr: PP-OCR recognizer dirs from train_ppocr_rec.py (rec.onnx + rec_dict.txt), read with
the same code as lao_line_ocr.py (48 px line, greedy CTC, normalize_lao_text). The line
images are already crops, so the detector is not used.
--openthai: the OpenThai Thai recognizer as shipped (rec.onnx + rec_dict.txt), lines prepared
with its "flatten" step. It writes Thai letters; --char_map thai turns them into the matching
Lao letters with THAI_TO_LAO below (a fixed spelling table, not fitted to any model or data).

Predictions go to <out>/<model name>/.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')

# Thai letter -> Lao letter, written from the two scripts, not learned from OCR output.
# 1. Letters both scripts have: the same letter (Unicode put most Lao letters at the Thai code point + 0x80).
#    Exception: Thai ย -> Lao ຍ, its usual spelling match (ຢ, at ย's +0x80 slot, matches Thai อย).
# 2. Thai-only letters (mostly for Pali/Sanskrit words): the Lao letter with the same sound and class,
#    as Lao spells such words (e.g. Thai ภาษา -> Lao ພາສາ).
# 3. Vowels, tone marks and digits: the same sign.
# Thai signs with no Lao match (ฤ ฦ ๅ ็ ฺ ๎ ๏ ๚ ๛ ฿) are left as they are and count as errors.
THAI_TO_LAO = {
    'ก': 'ກ', 'ข': 'ຂ', 'ค': 'ຄ', 'ง': 'ງ', 'จ': 'ຈ', 'ช': 'ຊ', 'ญ': 'ຍ', 'ด': 'ດ', 'ต': 'ຕ', 'ถ': 'ຖ',
    'ท': 'ທ', 'น': 'ນ', 'บ': 'ບ', 'ป': 'ປ', 'ผ': 'ຜ', 'ฝ': 'ຝ', 'พ': 'ພ', 'ฟ': 'ຟ', 'ม': 'ມ', 'ย': 'ຍ',
    'ร': 'ຣ', 'ล': 'ລ', 'ว': 'ວ', 'ส': 'ສ', 'ห': 'ຫ', 'อ': 'ອ', 'ฮ': 'ຮ',
    'ฃ': 'ຂ', 'ฅ': 'ຄ', 'ฆ': 'ຄ', 'ฉ': 'ສ', 'ซ': 'ຊ', 'ฌ': 'ຊ', 'ฎ': 'ດ', 'ฏ': 'ຕ', 'ฐ': 'ຖ', 'ฑ': 'ທ',
    'ฒ': 'ທ', 'ณ': 'ນ', 'ธ': 'ທ', 'ภ': 'ພ', 'ศ': 'ສ', 'ษ': 'ສ', 'ฬ': 'ລ',
    'ะ': 'ະ', 'ั': 'ັ', 'า': 'າ', 'ำ': 'ຳ', 'ิ': 'ິ', 'ี': 'ີ', 'ึ': 'ຶ', 'ื': 'ື', 'ุ': 'ຸ', 'ู': 'ູ',
    'เ': 'ເ', 'แ': 'ແ', 'โ': 'ໂ', 'ใ': 'ໃ', 'ไ': 'ໄ', 'ๆ': 'ໆ', 'ฯ': 'ຯ',
    '่': '່', '้': '້', '๊': '໊', '๋': '໋', '์': '໌', 'ํ': 'ໍ',
    **{chr(0x0E50 + i): chr(0x0ED0 + i) for i in range(10)},  # ๐-๙ -> ໐-໙
}


def find_checkpoint(name):
    """A .pt path as given, else data/<name>/<name>_best.pt, else _final.pt."""
    if name.endswith('.pt'):
        return name if os.path.exists(name) else None
    for kind in ('best', 'final'):
        path = f'data/{name}/{name}_{kind}.pt'
        if os.path.exists(path):
            return path
    return None


def crnn_reader(name, args, lm):
    """(description, read(image path) -> text) for a PyTorch CRNN checkpoint, or None."""
    import torch
    from PIL import Image
    from laoocr_core.model import build_model
    from laoocr_core.recognize import make_decoder, recognize_line

    ckpt_path = find_checkpoint(name)
    if not ckpt_path:
        return None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt['net_spec'].replace('###', str(ckpt['num_classes'])), ckpt['num_classes']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    inv_charset = {v: k for k, v in ckpt['charset'].items()}
    decoder, method = make_decoder(inv_charset, args.beam_width, args.wordlist, lm, args.lm_weight)
    m = re.match(r'\[?\d+,(\d+),', ckpt.get('net_spec', ''))
    target_h = int(m.group(1)) if m else 48

    def read(path):
        pil = Image.open(path).convert('L')
        return recognize_line(model, pil, target_h, device, inv_charset, args.beam_width, decoder)

    return f'CRNN, {method}, {os.path.basename(ckpt_path)}', read


def flatten_line(bgr, height=48):
    """OpenThai's "flatten" line preparation (iapp OpenThai2.2 runtime/line_engine.py, Apache-2.0):
    scale to the recognizer height, then dark text on white whatever the background, by taking
    away each column's background (median of the top and bottom margin rows)."""
    import cv2
    import numpy as np
    h, w = bgr.shape[:2]
    bgr = cv2.resize(bgr, (max(1, math.ceil(height * w / max(h, 1))), height))
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    k = max(2, h // 6)
    bg = np.median(np.concatenate([g[:k], g[-k:]], 0), axis=0).astype(np.uint8)
    win = max(3, min(h | 1, 255))
    bg = cv2.medianBlur(np.ascontiguousarray(np.repeat(bg[None, :], 3, 0)), win)[1].astype(np.float32)
    d = np.abs(g.astype(np.float32) - bg[None, :])
    hist = np.cumsum(np.bincount(d.astype(np.uint8).ravel(), minlength=256))
    hi = max(float(np.searchsorted(hist, 0.98 * hist[-1])), 24.0)
    return cv2.cvtColor((255 - np.clip(d * (255.0 / hi), 0, 255)).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def ppocr_reader(model_dir, openthai=False, char_map=None):
    """(description, read(image path) -> text) for a PP-OCR recognizer dir (rec.onnx + rec_dict.txt), or None.

    openthai: prepare lines as the OpenThai runtime does ("flatten"); char_map: {char: replacement}
    applied to the output (e.g. Thai letter -> Lao letter) before normalize_lao_text."""
    rec_path, dict_path = os.path.join(model_dir, 'rec.onnx'), os.path.join(model_dir, 'rec_dict.txt')
    if not (os.path.exists(rec_path) and os.path.exists(dict_path)):
        return None
    import onnxruntime as ort
    from gen_data_from_text import normalize_lao_text
    from lao_line_ocr import ctc_greedy, load_bgr, load_chars, prep_line

    sess = ort.InferenceSession(rec_path, providers=['CPUExecutionProvider'])
    name = sess.get_inputs()[0].name
    chars = load_chars(dict_path)
    table = str.maketrans(char_map) if char_map else None

    def read(path):
        img = load_bgr(path)
        x = prep_line(flatten_line(img) if openthai else img)
        probs = sess.run(None, {name: x[None]})[0][0]
        text = ctc_greedy(probs[:max(1, x.shape[2] // 8)], chars)[0]
        return normalize_lao_text(text.translate(table) if table else text)

    kind = 'OpenThai (flatten)' if openthai else 'PP-OCR'
    return f'{kind}, greedy, rec.onnx' + (f', char map ({len(char_map)} letters)' if char_map else ''), read


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', required=True, help='Folder of line images (+ .gt.txt)')
    ap.add_argument('--models', nargs='*', default=[], help='CRNN model names (data/<name>/) or .pt files')
    ap.add_argument('--ppocr', nargs='*', default=[], help='PP-OCR model dirs with rec.onnx + rec_dict.txt')
    ap.add_argument('--openthai', nargs='*', default=[],
                    help='OpenThai model dirs (rec.onnx + rec_dict.txt), lines prepared as its runtime does')
    ap.add_argument('--char_map', default='', metavar='thai|JSON',
                    help='--openthai: "thai" = the built-in THAI_TO_LAO table, or a JSON {"from": "to"} file; '
                         'predictions then go to <out>/<model>-map/')
    ap.add_argument('--out', default='preds', help='Predictions go to <out>/<model>/ (default: preds)')
    ap.add_argument('--beam_width', type=int, default=0, help='CRNN: 0 = greedy (default), N > 1 = beam search')
    ap.add_argument('--wordlist', default='', help='CRNN beam search: word list for DAWG scoring')
    ap.add_argument('--lm_corpus', default='', help='CRNN beam search: text file or .gt.txt folder for an n-gram LM')
    ap.add_argument('--lm_weight', type=float, default=0.5)
    ap.add_argument('--eval', default='', metavar='EVAL_PY', help="Score each model with LaoOCRBench's eval.py")
    args = ap.parse_args()
    if not (args.models or args.ppocr or args.openthai):
        ap.error('give --models, --ppocr and/or --openthai')
    char_map = None
    if args.char_map == 'thai':
        char_map = THAI_TO_LAO
    elif args.char_map:
        char_map = json.load(open(args.char_map, encoding='utf-8'))

    images = sorted(f for f in os.listdir(args.images) if f.lower().endswith(IMAGE_EXTS))
    if not images:
        sys.exit(f'No images in {args.images}')
    lm = None
    if args.models and args.beam_width > 1:
        from laoocr_core.recognize import load_lm
        lm = load_lm(args.lm_corpus)

    jobs = [(m, os.path.basename(m)[:-3] if m.endswith('.pt') else m, lambda m=m: crnn_reader(m, args, lm))
            for m in args.models]
    jobs += [(d, os.path.basename(os.path.normpath(d)), lambda d=d: ppocr_reader(d)) for d in args.ppocr]
    jobs += [(d, os.path.basename(os.path.normpath(d)) + ('-map' if char_map else ''),
              lambda d=d: ppocr_reader(d, openthai=True, char_map=char_map)) for d in args.openthai]

    for given, tag, make in jobs:
        reader = make()
        if reader is None:
            print(f'  [skip] {given}: no model found', flush=True)
            continue
        desc, read = reader
        out_dir = os.path.join(args.out, tag)
        os.makedirs(out_dir, exist_ok=True)
        print(f'\n  {tag}: {len(images)} lines, {desc} -> {out_dir}', flush=True)
        for f in images:
            text = read(os.path.join(args.images, f))
            with open(os.path.join(out_dir, os.path.splitext(f)[0] + '.txt'), 'w', encoding='utf-8') as fh:
                fh.write(text)
        if args.eval:
            subprocess.run([sys.executable, args.eval, '--gt', args.images, '--pred', out_dir], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
