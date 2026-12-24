#!/usr/bin/env python3
"""
Fine-tune a PP-OCRv6 line recognizer (tiny, small or medium) for Lao in PyTorch, then export
it for lao_line_ocr.py.

The recipe of iapp/OpenThai2.0-OCR-Text, for Lao: keep the pretrained backbone, give the
last layer one output per Lao dictionary character (+ CTC blank + space), train with CTC
on 48 px high line images. The detector is used as shipped.

Input: a dataset dir made by to_paddleocr.py (train_list.txt, val_list.txt, lao_dict.txt).

    python train_ppocr_rec.py train --data paddle_data --out models/lao_tiny --epochs 30
    python train_ppocr_rec.py export --out models/lao_tiny       # re-export only
    python lao_line_ocr.py models/lao_tiny page.png

--size picks the model (parameters with a 158-class Lao+English output layer):
    tiny    0.56M  LCNetV4 backbone, no sequence layer (default)
    small   3.0M   wider LCNetV4 + 2 LightSVTR attention blocks
    medium  15.6M  wider again, same layout as small
All three see one output frame per 8 px of line width, so rec.onnx is read the same way.

--init picks the starting weights: the official PP-OCRv6 recognizer of that size (default),
any transformers checkpoint of the same model, a .pt state dict (e.g. OpenThai's
pytorch/rec_weights.pt, a tiny model), or "none" for random weights. Tensors whose shape
does not match (the output layer) start fresh.

--kernel 5 (with --init none) trains 5x5 instead of 3x3 depthwise convs in every backbone block;
the stem stays 3x3. The size is saved in best/config.json, so export and reading need no flag.

Output dir: best/ (transformers checkpoint, lowest val CER), rec.onnx, rec_dict.txt, det.onnx,
train_args.json and train.log (everything the train command prints, written as it goes).
"""

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from gen_data_from_text import normalize_lao_text
from lao_line_ocr import REC_HEIGHT, load_bgr, load_chars, pad_batch, prep_line, ctc_greedy
from laoocr_core import label_units
from laoocr_core.metrics import strict_cer_counts

SIZES = ('tiny', 'small', 'medium')
OFFICIAL_INIT = {s: f'PaddlePaddle/PP-OCRv6_{s}_rec_safetensors' for s in SIZES}
DEFAULT_DET = 'PaddlePaddle/PP-OCRv6_tiny_det_onnx'
STRIDE = 8  # input pixels per output frame (all three sizes)


def _stage(c_in, c_out, flags):
    """LCNetV4 stage 3 or 4: a block c_in -> c_out that halves the height ([2, 1] stride), then
    blocks at c_out. flags: the last field of each block config, as in the official config.json."""
    return [[3, c_in, c_out, [2, 1], flags[0]]] + [[3, c_out, c_out, 1, f] for f in flags[1:]]


def _backbone(stem, stem_type, stages):
    return {'model_type': 'pp_lcnet_v4', 'stem_channels': stem, 'stem_type': stem_type,
            'out_features': ['stage1', 'stage2', 'stage3', 'stage4'], 'out_indices': [1, 2, 3, 4],
            'block_configs': stages}


# Architectures of PaddlePaddle/PP-OCRv6_{tiny,small,medium}_rec_safetensors (config.json), for
# --init none / .pt, without the output layer (head_out_channels is set from the dictionary).
SIZE_CONFIGS = {
    'tiny': {
        'backbone_config': _backbone([3, 24, 48], 'small', [
            [[3, 48, 48, 1, True]],
            [[3, 48, 48, 1, False]],
            _stage(48, 96, (False, True, False)),
            _stage(96, 160, (False, True, False, False))]),
        'hidden_size': 80,
    },
    'small': {
        'backbone_config': _backbone([3, 48, 96], 'large', [
            [[3, 96, 96, 1, True]],
            [[3, 96, 96, 1, False], [3, 96, 96, 1, False]],
            _stage(96, 192, (False, True, False, True, False, True, False)),
            _stage(192, 384, (False, True, False))]),
        'hidden_act': 'silu', 'hidden_size': 120, 'mlp_ratio': 2.0, 'depth': 2, 'conv_kernel_size': [1, 7],
    },
    'medium': {
        'backbone_config': _backbone([3, 64, 128], 'large', [
            [[3, 128, 128, 1, True]],
            [[3, 128, 256, 1, False], [3, 256, 256, 1, False], [3, 256, 256, 1, True]],
            _stage(256, 512, (False, True, False, True, False, True, False)),
            _stage(512, 768, (False, True, False))]),
        'hidden_act': 'silu', 'hidden_size': 192, 'mlp_ratio': 4.0, 'depth': 2, 'conv_kernel_size': [1, 7],
    },
}


# ----------------------------------------------------------------------------
#  Model
# ----------------------------------------------------------------------------

def model_classes(size):
    """(config class, model class) of a size; medium uses the small model code with a wider config."""
    if size == 'tiny':
        from transformers import PPOCRV6TinyRecConfig, PPOCRV6TinyRecForTextRecognition
        return PPOCRV6TinyRecConfig, PPOCRV6TinyRecForTextRecognition
    from transformers import PPOCRV6SmallRecConfig, PPOCRV6SmallRecForTextRecognition
    return PPOCRV6SmallRecConfig, PPOCRV6SmallRecForTextRecognition


def output_layer(model):
    """The last Linear layer (one output per class)."""
    return model.head.fc2 if hasattr(model.head, 'fc2') else model.head.head


def size_config(size, kernel=3):
    """SIZE_CONFIGS[size] with kernel x kernel depthwise convs in every backbone block (not the stem)."""
    cfg = copy.deepcopy(SIZE_CONFIGS[size])
    for stage in cfg['backbone_config']['block_configs']:
        for block in stage:
            block[0] = kernel
    return cfg


def build_model(num_classes, init='', size='tiny', kernel=3):
    config_cls, model_cls = model_classes(size)
    init = init or OFFICIAL_INIT[size]
    if kernel != 3 and init != 'none':
        sys.exit(f'  ERROR: --kernel {kernel} needs --init none; pretrained weights keep their own kernel size')
    if init == 'none' or init.endswith('.pt'):
        model = model_cls(config_cls(**size_config(size, kernel), head_out_channels=num_classes))
        if init.endswith('.pt'):
            load_matching(model, torch.load(init, map_location='cpu', weights_only=True))
    else:
        cfg = config_cls.from_pretrained(init)
        if cfg.model_type != config_cls.model_type or cfg.hidden_size != SIZE_CONFIGS[size]['hidden_size']:
            sys.exit(f'  ERROR: --init {init} is not a PP-OCRv6-{size} recognizer; use the matching --size')
        model = model_cls.from_pretrained(init)
    fc = output_layer(model)
    if fc.out_features != num_classes:
        new = nn.Linear(fc.in_features, num_classes)
        if hasattr(model.head, 'fc2'):
            model.head.fc2 = new
        else:
            model.head.head = new
        model.config.head_out_channels = num_classes
    return model


def load_matching(model, state):
    """Load every tensor of `state` whose name and shape match the model; report what was skipped."""
    for key in ('state_dict', 'model', 'net'):  # 'net': OpenThai's pytorch/rec_weights.pt
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    state = {k.removeprefix('module.').removeprefix('m.'): v for k, v in state.items()}
    own = model.state_dict()
    ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    if not ok:
        raise ValueError('no tensor in the .pt file matches this PP-OCRv6 recognizer (wrong file or --size?)')
    model.load_state_dict(ok, strict=False)
    print(f'  init: loaded {len(ok)}/{len(own)} tensors, {len(own) - len(ok)} start fresh')


def ctc_logits(model, x):
    """(N, 3, 48, W) -> (N, W/8, C) raw scores. Same layers as the model's forward, minus its softmax."""
    hd = model.head
    if not hasattr(hd, 'fc2'):                               # small / medium: LightSVTR encoder + Linear
        return hd.head(hd.encoder(model.model(x).last_hidden_state).last_hidden_state)
    h = model.model(x).last_hidden_state.squeeze(2)          # tiny: conv projection + 2 Linear
    h = hd.act_fn(hd.norm1(hd.conv1(h)))
    h = hd.act_fn(hd.norm2(hd.conv2(h)))
    return hd.fc2(hd.fc1(h.transpose(1, 2)))


class ProbsModel(nn.Module):
    """What rec.onnx computes: per-frame class probabilities."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return F.softmax(ctc_logits(self.model, x), dim=-1)


# ----------------------------------------------------------------------------
#  Data
# ----------------------------------------------------------------------------

def read_labels(list_file):
    """[(image path, label)] from a PaddleOCR list file ("<path>\\t<label>" per line)."""
    rows = []
    with open(list_file, encoding='utf-8') as f:
        for line in f:
            path, _, label = line.rstrip('\n').partition('\t')
            if label:
                rows.append((path, label))
    return rows


class LineList(Dataset):
    """Line images and their CTC labels. unit = what one label is (laoocr_core/label_units.py):
    'codepoint' (one per character, as before) or a Lao cluster unit. A cluster missing from the
    dictionary is spelled as its characters; a line with a character missing from the
    dictionary is skipped."""

    def __init__(self, data_dir, list_file, char_to_id, max_w, unit='codepoint'):
        self.data_dir, self.max_w = data_dir, max_w
        self.rows, unknown = [], 0
        for path, label in read_labels(list_file):
            ids, dropped = label_units.encode(label, char_to_id, unit)
            if dropped:
                unknown += 1
                continue
            self.rows.append((path, label, ids))
        if unknown:
            print(f'  {list_file}: skipped {unknown} lines with characters missing from the dictionary')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label, ids = self.rows[i]
        x = prep_line(load_bgr(os.path.join(self.data_dir, path)), REC_HEIGHT, self.max_w)
        return x, ids, label


def collate(items):
    xs, ys, labels = zip(*items)
    return (torch.from_numpy(pad_batch(xs)),
            torch.tensor([t for y in ys for t in y], dtype=torch.long),
            torch.tensor([len(y) for y in ys], dtype=torch.long),
            torch.tensor([max(1, x.shape[2] // STRIDE) for x in xs], dtype=torch.long),
            list(labels))


def frames_needed(ids):
    """Fewest CTC frames that can emit `ids`: one per label, plus a blank between equal neighbours."""
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


# ----------------------------------------------------------------------------
#  Train / evaluate / export
# ----------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, chars, device, show=0):
    """(CER, mean CTC loss per batch, up to `show` (GT, prediction) pairs) over the loader."""
    model.eval()
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    errors = total = 0
    loss_sum, n_batches = 0.0, 0
    shown = []
    for x, targets, tgt_lens, in_lens, labels in loader:
        logits = ctc_logits(model, x.to(device)).float()
        log_probs = F.log_softmax(logits, dim=-1)
        loss_sum += ctc(log_probs.transpose(0, 1), targets, in_lens, tgt_lens).item()
        n_batches += 1
        probs = log_probs.exp().cpu().numpy()
        for p, n, gt in zip(probs, in_lens.tolist(), labels):
            pred = normalize_lao_text(ctc_greedy(p[:n], chars)[0])
            e, t = strict_cer_counts(pred, gt)
            errors, total = errors + e, total + t
            if len(shown) < show:
                shown.append((gt, pred))
    model.train()
    return errors / max(total, 1), loss_sum / max(n_batches, 1), shown


class _Tee:
    """Writes to the screen and to a log file, flushing both on every write so the log stays current."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, 'w', encoding='utf-8')

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        self.stream.flush()
        self.file.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def cmd_train(args):
    os.makedirs(args.out, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, os.path.join(args.out, 'train.log'))
    print('  command: ' + ' '.join(sys.argv))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dict_path = os.path.join(args.data, 'lao_dict.txt')
    train_list = os.path.join(args.data, 'train_list.txt')
    dict_lines = load_chars(dict_path)[1:-1]               # without blank and space
    unit = args.label_unit
    if unit != 'codepoint':
        # Cluster labels (experiment E3): every dictionary character stays a class, and the
        # clusters of the training labels are added after them, so rec_dict.txt still decodes by
        # joining class strings (lao_line_ocr.py needs no change).
        found = label_units.build_charset((t for _, t in read_labels(train_list)), unit, args.min_cluster_count)
        known = set(dict_lines)
        dict_lines += sorted(k for k in found if len(k) > 1 and k not in known)
    chars = [''] + dict_lines + [' ']                       # PaddleOCR layout, as load_chars returns
    char_to_id = {c: i for i, c in enumerate(chars) if c}

    train_set = LineList(args.data, train_list, char_to_id, args.max_w, unit)
    val_set = LineList(args.data, os.path.join(args.data, 'val_list.txt'), char_to_id, args.max_w, unit)
    if not len(train_set):
        sys.exit('  ERROR: train_list.txt has no usable lines')
    if not len(val_set):
        sys.exit('  ERROR: val_list.txt is empty; run to_paddleocr.py with --val-ratio > 0')

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = build_model(len(chars), args.init, args.size, args.kernel).to(device)
    kernel = model.config.backbone_config.block_configs[0][0][0]
    print(f'  model: PP-OCRv6-{args.size}, {sum(p.numel() for p in model.parameters()):,} parameters, '
          f'{len(chars)} classes, {kernel}x{kernel} kernels, init {args.init or OFFICIAL_INIT[args.size]}, device {device}')
    print(f'  data: {len(train_set)} train, {len(val_set)} val lines')
    if unit != 'codepoint':
        n_lab = sum(len(ids) for _, _, ids in train_set.rows)
        n_chr = sum(len(lab) for _, lab, _ in train_set.rows)
        print(f'  label unit: {unit} ({len(chars) - len(load_chars(dict_path))} cluster classes added); '
              f'labels per line {n_lab / len(train_set):.1f} vs characters {n_chr / len(train_set):.1f}')

    kw = dict(collate_fn=collate, num_workers=args.workers, pin_memory=device.type == 'cuda')
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=False, **kw)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **kw)
    # Training accuracy: the same random training lines every epoch, scored like the val set
    n_tr = len(val_set) if args.train_eval_lines is None else min(args.train_eval_lines, len(train_set))
    tr_eval_loader = None
    if n_tr > 0:
        pick = sorted(random.Random(args.seed).sample(range(len(train_set)), n_tr))
        tr_eval_loader = DataLoader(Subset(train_set, pick), batch_size=args.batch_size, shuffle=False, **kw)
        print(f'  train accuracy: scored on {n_tr} fixed training lines each epoch')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=min(0.3, 500 / steps))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'rec_dict.txt'), 'w', encoding='utf-8') as f:
        f.write(''.join(c + '\n' for c in dict_lines))      # one class per line; may be a cluster
    with open(os.path.join(args.out, 'train_args.json'), 'w', encoding='utf-8') as f:
        json.dump({**vars(args), 'num_classes': len(chars)}, f, ensure_ascii=False, indent=2)
    best = math.inf
    model.train()
    for epoch in range(1, args.epochs + 1):
        t0, loss_sum, n_batches, too_long = time.time(), 0.0, 0, 0
        for x, targets, tgt_lens, in_lens, _ in train_loader:
            # A line too long for its image width cannot be emitted by CTC; zero_infinity drops it.
            pos = 0
            for L, n in zip(tgt_lens.tolist(), in_lens.tolist()):
                too_long += frames_needed(targets[pos:pos + L].tolist()) > n
                pos += L
            log_probs = F.log_softmax(ctc_logits(model, x.to(device)).float(), dim=-1)
            loss = ctc(log_probs.transpose(0, 1), targets, in_lens, tgt_lens)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            loss_sum, n_batches = loss_sum + loss.item(), n_batches + 1

        cer, val_loss, samples = evaluate(model, val_loader, chars, device, show=3)
        train_part = ''
        if tr_eval_loader is not None:
            tr_cer, _, _ = evaluate(model, tr_eval_loader, chars, device)
            train_part = f'train CER {tr_cer:.4f} (accuracy {100 * (1 - tr_cer):.1f})  '
        mark = ''
        if cer < best:
            best, mark = cer, '  * best, saved'
            model.save_pretrained(os.path.join(args.out, 'best'))
        print(f'  epoch {epoch}/{args.epochs}  loss {loss_sum / max(n_batches, 1):.4f}  {train_part}val loss {val_loss:.4f}  val CER {cer:.4f} '
              f'(accuracy {100 * (1 - cer):.1f})  {time.time() - t0:.0f}s{mark}')
        if too_long:
            print(f'    {too_long} lines were too long for their image width and gave no gradient')
        for gt, pred in samples:
            print(f'    GT:   {gt}\n    PRED: {pred}')

    print(f'\n  best val CER {best:.4f}')
    cmd_export(args)


def cmd_export(args):
    best = os.path.join(args.out, 'best')
    if not os.path.isdir(best):
        sys.exit(f'  ERROR: no checkpoint in {best}; train first')
    with open(os.path.join(best, 'config.json'), encoding='utf-8') as f:
        model_type = json.load(f)['model_type']
    model_cls = model_classes('tiny' if model_type == 'pp_ocrv6_tiny_rec' else 'small')[1]
    model = ProbsModel(model_cls.from_pretrained(best)).eval()
    onnx_path = os.path.join(args.out, 'rec.onnx')
    torch.onnx.export(model, torch.zeros(1, 3, REC_HEIGHT, 320), onnx_path, input_names=['x'],
                      output_names=['probs'], dynamic_axes={'x': {0: 'n', 3: 'w'}, 'probs': {0: 'n', 1: 't'}},
                      opset_version=17, dynamo=False)

    import onnxruntime as ort
    x = np.random.default_rng(0).uniform(-1, 1, (2, 3, REC_HEIGHT, 200)).astype(np.float32)
    ref = model(torch.from_numpy(x)).detach().numpy()
    got = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider']).run(None, {'x': x})[0]
    diff = float(np.abs(ref - got).max())
    print(f'  exported {onnx_path} (ONNX vs PyTorch max difference {diff:.2e})')
    if diff > 1e-3:
        sys.exit('  ERROR: ONNX output does not match PyTorch')

    det_path = os.path.join(args.out, 'det.onnx')
    if args.det == 'none':
        pass
    elif os.path.isfile(args.det):
        shutil.copy(args.det, det_path)
    elif not os.path.exists(det_path):
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(args.det, 'inference.onnx'), det_path)
    if os.path.exists(det_path):
        print(f'  detector: {det_path}')
    print(f'\n  Read a page:  python lao_line_ocr.py {args.out} page.png')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train', help='Fine-tune, keep the best val checkpoint, then export')
    t.add_argument('--data', required=True, help='Dataset dir from to_paddleocr.py')
    t.add_argument('--size', default='tiny', choices=SIZES,
                   help='PP-OCRv6 recognizer size: tiny (0.56M parameters, default), small (3.0M), medium (15.6M)')
    t.add_argument('--init', default='',
                   help='Starting weights: the official recognizer of --size (default, '
                        'PaddlePaddle/PP-OCRv6_<size>_rec_safetensors), a checkpoint dir, a .pt file, or none')
    t.add_argument('--kernel', type=int, default=3, choices=(3, 5, 7),
                   help='Depthwise kernel size in the backbone blocks (default 3, as PP-OCRv6); 5 and 7 need --init none')
    t.add_argument('--epochs', type=int, default=30)
    t.add_argument('--batch_size', type=int, default=64)
    t.add_argument('--lr', type=float, default=1e-3)
    t.add_argument('--weight_decay', type=float, default=1e-4)
    t.add_argument('--max_w', type=int, default=1600, help='Widest line image in pixels after scaling to 48 px high')
    t.add_argument('--workers', type=int, default=4)
    t.add_argument('--train_eval_lines', type=int, default=None,
                   help='Training lines scored each epoch for train accuracy (default: as many as val; 0 = off)')
    t.add_argument('--device', default='', help='cuda / cpu (default: cuda if available)')
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--label_unit', default='codepoint', choices=label_units.LABEL_UNITS,
                   help='What one CTC class is: codepoint (default, one per character); cluster = a consonant '
                        'with its tone mark / upper / lower vowels; cluster_am = cluster + a following ຳ; '
                        'open = cluster, only clusters seen --min_cluster_count times')
    t.add_argument('--min_cluster_count', type=int, default=label_units.DEFAULT_MIN_CLUSTER_COUNT,
                   help='open: occurrences in the training labels a cluster needs to become a class (default 20)')
    e = sub.add_parser('export', help='Export best/ to rec.onnx and fetch the detector')
    for q in (t, e):
        q.add_argument('--out', required=True, help='Model dir')
        q.add_argument('--det', default=DEFAULT_DET,
                       help=f'Detector: a .onnx file, a Hugging Face repo (default {DEFAULT_DET}) or "none"')
    args = p.parse_args(argv)
    (cmd_train if args.cmd == 'train' else cmd_export)(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
