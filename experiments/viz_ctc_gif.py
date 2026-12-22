#!/usr/bin/env python3
"""Animated GIF of how a CNN-LSTM-CTC model reads one Lao line.

A cursor sweeps the line image frame by frame. The middle row shows the LSTM output
(the most likely class at each CTC frame, with its probability); the bottom row shows
the characters that greedy CTC decoding keeps (merge repeats, drop blanks), with their
code points. Marks above or below the consonant (tone, upper/lower vowel, subscript ລ)
are drawn in orange.

  python experiments/viz_ctc_gif.py --checkpoint data/B0/B0_best.pt \\
      --image data/lao-ground-truth-test/synth_0000012.jpg --out assets/viz/ctc_decode.gif

--gt defaults to the .gt.txt next to the image; it is only printed, never used for decoding.
"""
import argparse
import os
import sys
import unicodedata

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from laoocr_core.lao_classes import get_component_type  # noqa: E402
from laoocr_core.model import build_model, output_lengths  # noqa: E402

W, H, M = 1280, 760, 40
STACKED = {'tone', 'upper_vowel', 'lower_vowel', 'special'}

INK, MUTED, FAINT = (31, 35, 41), (110, 116, 128), (225, 228, 233)
PINK, PINK_BG = (226, 74, 140), (252, 228, 238)
ORANGE, ORANGE_BG = (204, 102, 26), (253, 238, 222)
BLANK_BG, BOX_BG = (242, 243, 245), (240, 241, 243)


def _font(candidates, size):
    for path in candidates:
        path = os.path.expanduser(path)
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def fonts():
    ui = ['~/Library/Fonts/Inter_18pt-Regular.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf',
          '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    ui_b = ['~/Library/Fonts/Inter_18pt-SemiBold.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']
    lao = ['~/Library/Fonts/NotoSansLao-Regular.ttf', '/usr/share/fonts/truetype/noto/NotoSansLao-Regular.ttf',
           'fonts/phetsarath_ot.ttf']
    mono = ['/System/Library/Fonts/Menlo.ttc', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf']
    return {
        'title': _font(ui_b, 30), 'head': _font(ui_b, 21), 'body': _font(ui, 17), 'small': _font(ui, 14),
        'lao': _font(lao, 30), 'lao_s': _font(lao, 22), 'legend': _font(lao, 15), 'mono': _font(mono, 12), 'mono_s': _font(mono, 11),
    }


# ── model ────────────────────────────────────────────────────────────────────

def load(checkpoint):
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    n = ck['num_classes']
    model = build_model(ck['net_spec'].replace('###', str(n)), n)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    cs = ck['charset']
    inv = {v: k for k, v in cs.items()} if isinstance(cs, dict) else dict(enumerate(cs))
    height = int(ck['net_spec'].strip('[]').split()[0].split(',')[1])
    return model, inv, height, ck['net_spec'].replace('###', str(n))


def run(model, image_path, height):
    """Per-frame (argmax class, its probability), the resized grey line, and T."""
    pil = Image.open(image_path).convert('L')
    w, h = pil.size
    pil = pil.resize((max(1, int(w * height / h)), height), Image.BILINEAR)
    x = torch.from_numpy((np.array(pil, np.float32) - 127.5) / 127.5)[None, None]
    with torch.no_grad():
        out = model(x)                                   # (1, T, C) log-probs
    probs = out[0].float().exp() if out[0].max() <= 0 else out[0].float().softmax(-1)
    p, idx = probs.max(-1)
    t_len = int(output_lengths(model, torch.tensor([pil.width]))[0])
    return idx[:t_len].tolist(), p[:t_len].tolist(), pil


def collapse(idx, inv):
    """Greedy CTC: list of (frame, char) kept, and per-frame state blank / new / repeat."""
    kept, state, prev = [], [], -1
    for t, i in enumerate(idx):
        if i == 0:
            state.append('blank')
        elif i == prev:
            state.append('repeat')
        else:
            state.append('new')
            kept.append((t, inv.get(i, '?')))
        prev = i
    return kept, state


def groups(kept):
    """Runs of one base character followed by its stacked marks: (first, last) indices into kept."""
    out, i = [], 0
    while i < len(kept):
        j = i
        while j + 1 < len(kept) and get_component_type(kept[j + 1][1]) in STACKED:
            j += 1
        if j > i:
            out.append((i, j))
        i = j + 1
    return out


# ── drawing helpers ──────────────────────────────────────────────────────────

def is_mark(ch):
    return unicodedata.category(ch) == 'Mn'


def draw_symbol(d, cx, cy, ch, font, fill):
    """One code point centred on (cx, cy). Combining marks sit on a dotted circle (no shaping needed)."""
    if ch == ' ':
        s = font.size * 0.32
        d.line([(cx - s, cy + s * 0.2), (cx - s, cy + s * 0.7), (cx + s, cy + s * 0.7), (cx + s, cy + s * 0.2)],
               fill=fill, width=2)
        return
    if not is_mark(ch):
        d.text((cx, cy), ch, font=font, fill=fill, anchor='mm')
        return
    # Dotted circle drawn centred, mark placed so its ink is centred over the circle's ink,
    # on the same baseline (keeps it above / below as the font designs it).
    base_y = cy + font.size * 0.32
    cb = font.getbbox('◌', anchor='ls')
    circle_cx = (cb[0] + cb[2]) / 2
    d.text((cx - circle_cx, base_y), '◌', font=font, fill=(185, 189, 197), anchor='ls')
    mb = font.getbbox(ch, anchor='ls')
    d.text((cx - (mb[0] + mb[2]) / 2, base_y), ch, font=font, fill=fill, anchor='ls')


def text_right(d, x, y, s, font, fill):
    d.text((x, y), s, font=font, fill=fill, anchor='ra')


# ── frame ────────────────────────────────────────────────────────────────────

def layout(line):
    max_w, max_h = W - 2 * M - 120, 140
    scale = min(max_w / line.width, max_h / line.height)
    dw, dh = int(line.width * scale), int(line.height * scale)
    return (W - dw) // 2, 92, dw, dh


def render(cursor, ctx, final=False):
    f, idx, p, inv, kept, state = ctx['f'], ctx['idx'], ctx['p'], ctx['inv'], ctx['kept'], ctx['state']
    T = len(idx)
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im, 'RGBA')
    d.text((M, 26), 'How a CNN-LSTM-CTC model reads one Lao line', font=f['title'], fill=INK)

    ix, iy, dw, dh = ctx['box']
    im.paste(ctx['line_rgb'], (ix, iy))
    d.rectangle([ix - 1, iy - 1, ix + dw, iy + dh], outline=FAINT)
    fx = lambda t: ix + (t + 0.5) / T * dw          # noqa: E731  centre of CTC frame t on screen

    # LSTM window: the frames shown in the middle row, shaded on the image
    win = ctx['win']
    lo = max(0, min(cursor - win // 2, T - win))
    hi = min(T, lo + win)
    if not final:
        d.rectangle([fx(lo) - dw / T / 2, iy, fx(hi - 1) + dw / T / 2, iy + dh], fill=PINK + (28,))

    # ticks under the image at every kept frame so far
    for t, ch in kept:
        if t > cursor:
            break
        col = ORANGE if get_component_type(ch) in STACKED else PINK
        d.line([(fx(t), iy + dh + 4), (fx(t), iy + dh + 16)], fill=col, width=3)

    if not final:
        x = fx(cursor)
        d.line([(x, iy - 8), (x, iy + dh + 16)], fill=PINK, width=3)
        d.text((x, iy - 12), f'CTC frame {cursor + 1} / {T}', font=f['mono'], fill=PINK, anchor='md')

    # ── middle row: LSTM output per frame ───────────────────────────────────
    y0 = iy + dh + 34
    d.text((M, y0), 'LSTM output: the most likely class at each CTC frame', font=f['head'], fill=INK)
    text_right(d, W - M, y0, f'{T} frames, one per {ctx["px_per_frame"]:.0f} px of the line',
               font=f['body'], fill=MUTED)
    cw = (W - 2 * M) / win
    cy0 = y0 + 38
    for k, t in enumerate(range(lo, hi)):
        x0 = M + k * cw
        visible = t <= cursor or final
        st = state[t]
        ch = inv.get(idx[t], '?')
        stacked = st != 'blank' and get_component_type(ch) in STACKED
        if not visible:
            d.rounded_rectangle([x0 + 2, cy0, x0 + cw - 2, cy0 + 56], 6, outline=FAINT)
            continue
        if st == 'blank':
            fill, outline, fg = BLANK_BG, None, MUTED
        elif st == 'repeat':
            fill, outline, fg = 'white', (ORANGE if stacked else PINK) + (110,), MUTED
        else:
            fill, outline, fg = (ORANGE_BG if stacked else PINK_BG), (ORANGE if stacked else PINK), INK
        d.rounded_rectangle([x0 + 2, cy0, x0 + cw - 2, cy0 + 56], 6, fill=fill, outline=outline,
                            width=2 if st == 'new' else 1)
        if st == 'blank':
            d.text((x0 + cw / 2, cy0 + 28), '–', font=f['head'], fill=MUTED, anchor='mm')
        else:
            draw_symbol(d, x0 + cw / 2, cy0 + 26, ch, f['lao_s'], fg)
        # probability bar
        bh = 22 * p[t]
        d.rectangle([x0 + 8, cy0 + 86 - bh, x0 + cw - 8, cy0 + 86],
                    fill=(MUTED if st == 'blank' else ORANGE if stacked else PINK) + (150,))
        d.text((x0 + cw / 2, cy0 + 90), f'{t + 1}', font=f['mono_s'], fill=MUTED, anchor='ma')
        if t == cursor and not final:
            d.rounded_rectangle([x0, cy0 - 3, x0 + cw, cy0 + 106], 8, outline=PINK, width=2)
    ly = cy0 + 116
    legend = [('–', BLANK_BG, None, 'blank: dropped'), ('ກ', PINK_BG, PINK, 'new symbol: kept'),
              ('ກ', 'white', PINK, 'same as previous frame: merged'), ('', None, None, 'bar = probability')]
    lx = M
    for sym, bg, ol, label in legend:
        if bg:
            d.rounded_rectangle([lx, ly, lx + 22, ly + 22], 4, fill=bg, outline=ol)
            draw_symbol(d, lx + 11, ly + 11, sym, f['small'] if sym == '–' else f['legend'],
                        MUTED if sym == '–' or bg == 'white' else INK)
            lx += 30
        d.text((lx, ly + 11), label, font=f['small'], fill=MUTED, anchor='lm')
        lx += d.textlength(label, font=f['small']) + 28

    # ── bottom row: characters after CTC collapse ───────────────────────────
    y1 = ly + 46
    shown = [(t, ch) for t, ch in kept if t <= cursor or final]
    d.text((M, y1), 'CTC decoding: merge repeats, drop blanks → output characters', font=f['head'], fill=INK)
    text_right(d, W - M, y1, f'{len(shown)} characters', font=f['head'], fill=PINK)
    n_all = max(1, len(kept))
    bw = min(44.0, (W - 2 * M) / n_all - 4)
    gap = 4
    by = y1 + 38
    for k, (t, ch) in enumerate(shown):
        x0 = M + k * (bw + gap)
        stacked = get_component_type(ch) in STACKED
        d.rounded_rectangle([x0, by, x0 + bw, by + 56], 7, fill=ORANGE_BG if stacked else BOX_BG,
                            outline=ORANGE if stacked else None, width=2)
        draw_symbol(d, x0 + bw / 2, by + 26, ch, f['lao'] if bw >= 34 else f['lao_s'], INK)
        d.text((x0 + bw / 2, by + 62), f'{ord(ch):04X}', font=f['mono_s'] if bw < 40 else f['mono'],
               fill=MUTED, anchor='ma')
        d.text((x0 + bw / 2, by + 78), f't{t + 1}', font=f['mono_s'], fill=PINK, anchor='ma')
    for a, b in ctx['groups']:
        if kept[b][0] > cursor and not final:
            continue
        xa, xb = M + a * (bw + gap), M + b * (bw + gap) + bw
        d.line([(xa, by + 98), (xb, by + 98)], fill=ORANGE, width=2)
        d.text(((xa + xb) / 2, by + 103), 'one column', font=f['mono_s'], fill=ORANGE, anchor='ma')

    # ── footer ──────────────────────────────────────────────────────────────
    fy = H - 110
    d.text((M, H - 30), f'Real output of {ctx["model_name"]}: {ctx["net_spec"]}   ·   t = CTC frame that emitted '
           'the character', font=f['small'], fill=MUTED)
    if final:
        lines = [
            'The LSTM scores every class (all characters + blank) at each frame. Greedy CTC keeps the top class, merges '
            'repeats',
            'and drops blanks. Tone marks and vowels above or below a consonant share its column, yet each needs a frame '
            'of its own,',
            'in Unicode order. If a mark never wins a frame, it is simply missing from the output.',
        ]
        for k, s in enumerate(lines):
            d.text((M, fy + k * 23), s, font=f['body'], fill=INK)
    return im


def to_palette(frames):
    """One shared 256-colour palette (no flicker), white kept exact, nearest-colour mapping.

    Pillow's quantize(palette=...) maps through a reduced-precision cache, which turns the white
    page into a light grey, so the mapping is done here on the unique colours of each frame.
    """
    sheet = Image.new('RGB', (W, H * 3), 'white')
    for k, fr in enumerate((frames[0], frames[len(frames) // 2], frames[-1])):
        sheet.paste(fr, (0, H * k))
    q = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    pal = np.array(q.getpalette()[:255 * 3], np.int32).reshape(-1, 3)
    pal = np.vstack([pal, [255, 255, 255]])                 # index 255 = exact white
    flat = pal.astype(np.uint8).flatten().tolist()
    out = []
    for fr in frames:
        rgb = np.asarray(fr, np.int32).reshape(-1, 3)
        packed, inverse = np.unique((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2], return_inverse=True)
        colours = np.stack([packed >> 16, (packed >> 8) & 255, packed & 255], 1)
        nearest = ((colours[:, None, :] - pal[None, :, :]) ** 2).sum(-1).argmin(1).astype(np.uint8)
        im = Image.fromarray(nearest[inverse.reshape(-1)].reshape(H, W), 'P')
        im.putpalette(flat)
        out.append(im)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True, help='a *_best.pt / *_final.pt from torch_train.py')
    ap.add_argument('--image', required=True, help='one text-line image')
    ap.add_argument('--gt', default=None, help='ground truth (default: <image>.gt.txt, if present); printed only')
    ap.add_argument('--out', default='assets/viz/ctc_decode.gif')
    ap.add_argument('--window', type=int, default=24, help='CTC frames shown in the LSTM row')
    ap.add_argument('--step', type=int, default=0, help='CTC frames per GIF frame (0 = about 60 GIF frames)')
    ap.add_argument('--ms', type=int, default=90, help='milliseconds per GIF frame')
    a = ap.parse_args(argv)

    model, inv, height, net_spec = load(a.checkpoint)
    idx, p, line = run(model, a.image, height)
    kept, state = collapse(idx, inv)
    pred = ''.join(ch for _, ch in kept)
    gt_path = a.gt or os.path.splitext(a.image)[0] + '.gt.txt'
    truth = open(gt_path, encoding='utf-8').read().strip() if os.path.exists(gt_path) else None
    print(f'prediction : {pred}')
    if truth is not None:
        print(f'truth      : {truth}  ({"match" if pred == truth else "DIFFERENT"})')

    ix, iy, dw, dh = layout(line)
    T = len(idx)
    ctx = {
        'f': fonts(), 'idx': idx, 'p': p, 'inv': inv, 'kept': kept, 'state': state, 'groups': groups(kept),
        'box': (ix, iy, dw, dh), 'line_rgb': line.convert('RGB').resize((dw, dh), Image.BILINEAR),
        'win': min(a.window, T), 'px_per_frame': line.width / T,
        'model_name': os.path.basename(a.checkpoint).rsplit('_', 1)[0], 'net_spec': net_spec,
    }
    step = a.step or max(1, round(T / 60))
    cursors = list(range(0, T, step))
    if cursors[-1] != T - 1:
        cursors.append(T - 1)
    frames = [render(c, ctx) for c in cursors] + [render(T - 1, ctx, final=True)]
    durations = [1200] + [a.ms] * (len(cursors) - 2) + [1500, 7000]

    gif = to_palette(frames)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    gif[0].save(a.out, save_all=True, append_images=gif[1:], duration=durations[:len(gif)], loop=0,
                optimize=False, disposal=1)
    print(f'wrote {a.out}: {len(gif)} frames, {os.path.getsize(a.out) / 1e6:.2f} MB, T = {T}')


if __name__ == '__main__':
    main()
