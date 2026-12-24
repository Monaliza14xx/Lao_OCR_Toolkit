#!/usr/bin/env python3
"""
gen_data_from_text.py — Synthetic OCR Training Data Generator

Renders text lines from a corpus file into .tif/.png/.jpg images with matching
.gt.txt ground truth files. Supports noise, blur, augmentation, .lstmf conversion,
and GPU-accelerated augmentations via PyTorch.

Usage:
    # Basic: render text to images (CPU)
    python3 gen_data_from_text.py \
        --corpus corpus.txt \
        --output_dir data/lao-ground-truth \
        --font /path/to/LaoFont.ttf \
        --count 10000

    # GPU-accelerated augmentation (recommended for large datasets)
    python3 gen_data_from_text.py \
        --corpus corpus.txt \
        --output_dir data/lao-ground-truth \
        --font /path/to/LaoFont.ttf \
        --count 50000 \
        --noise 0.3 --blur 0.3 --augment 0.5 \
        --device cuda --batch_size 256 \
        --ext png --to_lstmf

    # CPU multiprocessing (alternative)
    python3 gen_data_from_text.py \
        --corpus corpus.txt \
        --output_dir data/lao-ground-truth \
        --font font1.ttf font2.ttf font3.ttf \
        --count 100000 \
        --noise 0.4 --blur 0.3 --augment 0.6 \
        --device cpu --to_lstmf --workers 8
"""

import argparse
import io
import math
import multiprocessing
import os
import random
import re
import struct
import sys
import time
import unicodedata
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageFilter, ImageOps
from PIL import features as _pil_features


# ============================================================================
#  Text Rendering
# ============================================================================

def load_corpus(corpus_path, max_line_chars=200):
    """Load text lines from a UTF-8 corpus and normalize Lao orthography.

    Lines that are empty after normalization or longer than max_line_chars
    are skipped.
    """
    # Strict UTF-8 only: utf-16 / latin-1 fallbacks turn Lao bytes into mojibake.
    for encoding, errors in (('utf-8-sig', 'strict'), ('utf-8', 'replace')):
        try:
            lines = []
            with open(corpus_path, 'r', encoding=encoding, errors=errors) as f:
                for line in f:
                    line = normalize_lao_text(line)
                    if line and len(line) <= max_line_chars:
                        lines.append(line)
            if errors == 'replace':
                print(f"  Warning: malformed UTF-8 in {corpus_path}; bad bytes were replaced.")
            print(f"  Loaded corpus {corpus_path} ({len(lines)} lines)")
            return lines
        except UnicodeError:
            continue
    return []


# Lao codepoints that attach to the preceding base letter (no cursor advance of
# their own). ຳ (AM) is a spacing letter in Unicode, but its ring sits over the
# base, so it is drawn together with the base in the fallback renderer.
_LAO_COMBINING = frozenset([
    0x0EB1,  # MAI KAN        (above)
    0x0EB3,  # AM             (spacing, ring over base)
    0x0EB4, 0x0EB5, 0x0EB6, 0x0EB7,  # I, II, Y, YY (above)
    0x0EBB,  # MAI KON        (above)
    0x0EB8, 0x0EB9,  # U, UU  (below)
    0x0EBC,  # SEMIVOWEL LO   (below)
    0x0EC8, 0x0EC9, 0x0ECA, 0x0ECB,  # tone marks (above)
    0x0ECC,  # CANCELLATION MARK (above)
    0x0ECD,  # NIGGAHITA      (above)
])

_LAO_SUBSCRIPT_LO = '\u0EBC'
# Above/below vowel signs, including NIGGAHITA (ໍ), which is a vowel, not a tone.
_LAO_VOWEL_MARKS = frozenset([0x0EB1, 0x0EB4, 0x0EB5, 0x0EB6, 0x0EB7, 0x0EBB,
                              0x0EB8, 0x0EB9, 0x0EBC, 0x0ECD])
_LAO_TONE_MARKS = frozenset([0x0EC8, 0x0EC9, 0x0ECA, 0x0ECB, 0x0ECC])
_LAO_AM = '\u0EB3'
_ZERO_WIDTH = ('\u200b', '\u200c', '\u200d', '\u2060', '\ufeff')


def _split_grapheme_clusters(text):
    """Split text into clusters: one base character plus its Lao combining marks.

    Whitespace and non-Lao characters each form their own cluster.
    """
    clusters = []
    current = ''
    for ch in text:
        if ord(ch) in _LAO_COMBINING and current and not current.isspace():
            current += ch
        else:
            if current:
                clusters.append(current)
            current = ch
    if current:
        clusters.append(current)
    return clusters


def normalize_lao_text(text):
    """Return text in the standard Lao storage order used by real typed documents.

    - NFC, zero-width characters removed, whitespace collapsed and trimmed.
    - ໍ + າ typed as two characters (optionally with a tone mark between them)
      becomes the single letter ຳ, which renders identically.
    - Inside each cluster: base, subscript ຼ, vowel marks (incl. ໍ), tone marks,
      then ຳ. Tone marks are stored BEFORE ຳ, e.g. ນ້ຳ = ນ + ້ + ຳ, which is how
      Lao keyboards and real ground truth encode it.
    """
    if not text:
        return ''
    text = unicodedata.normalize('NFC', text)
    for zw in _ZERO_WIDTH:
        text = text.replace(zw, '')
    text = re.sub(r'\u0ECD([\u0EC8-\u0ECB]?)\u0EB2', '\\1\u0EB3', text)
    text = re.sub(r'\s+', ' ', text).strip()

    out = []
    for cluster in _split_grapheme_clusters(text):
        if len(cluster) > 1:
            base, marks = cluster[0], cluster[1:]
            vowels = [c for c in marks if ord(c) in _LAO_VOWEL_MARKS]
            vowels.sort(key=lambda c: c != _LAO_SUBSCRIPT_LO)  # ຼ first, rest keep order
            tones = [c for c in marks if ord(c) in _LAO_TONE_MARKS]
            am = [c for c in marks if c == _LAO_AM]
            cluster = base + ''.join(vowels) + ''.join(tones) + ''.join(am)
        out.append(cluster)
    return ''.join(out)


# ----------------------------------------------------------------------------
#  Fonts
# ----------------------------------------------------------------------------

_HAS_RAQM = _pil_features.check('raqm')
# Words with stacked marks: a font whose HarfBuzz output for these is much wider
# than the same word without marks has broken mark positioning.
_SHAPING_PROBES = ('ຂຶ້ນ', 'ເຂົ້າ', 'ນ້ຳ', 'ກີ່', 'ຜູ້', 'ຫຼ້າ')


@lru_cache(maxsize=None)
def _load_font(path, size, shaped):
    engine = ImageFont.Layout.RAQM if shaped else ImageFont.Layout.BASIC
    return ImageFont.truetype(path, size, layout_engine=engine)


@lru_cache(maxsize=None)
def _font_cmap(path):
    """Codepoints the font maps, or None when fontTools isn't installed."""
    try:
        from fontTools.ttLib import TTFont
        return frozenset(TTFont(path, lazy=True, fontNumber=0).getBestCmap())
    except Exception:
        return None


def font_covers(path, text):
    """True if the font has a glyph for every non-space character in text."""
    cmap = _font_cmap(path)
    return cmap is None or all(ord(c) in cmap for c in text if not c.isspace())


@lru_cache(maxsize=None)
def font_shapes_correctly(path):
    """True if HarfBuzz places stacked Lao marks sanely with this font.

    Some fonts (e.g. phetsarath_ot.ttf) have mark tables that push a tone mark
    over a vowel ~1300 px to the right under HarfBuzz; those use the fallback
    cluster renderer instead.
    """
    if not _HAS_RAQM:
        return False
    try:
        f = _load_font(path, 40, True)
        for word in _SHAPING_PROBES:
            base = ''.join(c for c in word if unicodedata.category(c) != 'Mn')
            if f.getlength(word) > f.getlength(base) + 8:
                return False
        return True
    except Exception:
        return False


@lru_cache(maxsize=None)
def font_has_own_digits(path):
    """True if the font draws 0-9 as real Arabic digits.

    Some Lao fonts draw ໐-໙ for the characters 0-9, and some have no 0-9 at all
    (every digit is the same empty box). Either would not match the label.
    """
    if not font_covers(path, '0123456789'):
        return False
    f = _load_font(path, 40, False)

    def shape(ch):  # the digit's ink, stretched to 32x32
        m = f.getmask(ch)
        return np.asarray(Image.frombytes('L', m.size, bytes(m)).resize((32, 32)), dtype=np.float32) / 255

    arabic, lao = [shape(c) for c in '0123456789'], [shape(c) for c in '໐໑໒໓໔໕໖໗໘໙']
    if any(np.array_equal(arabic[0], a) for a in arabic[1:]):
        return False
    # Median, because 0 and ໐ look alike in every font. Measured: 0.05 or less in
    # the fonts that draw Lao digits for 0-9, 0.30 or more in all others.
    return np.median([np.abs(a - l).mean() for a, l in zip(arabic, lao)]) > 0.15


def _is_lao(ch):
    return 0x0E80 <= ord(ch) <= 0x0EFF


def _script_runs(text):
    """Split text into [is_lao, run] pieces; spaces join the run they follow."""
    runs = []
    for ch in text:
        lao = runs[-1][0] if (ch.isspace() and runs) else (_is_lao(ch) or ch.isspace())
        if runs and runs[-1][0] == lao:
            runs[-1][1] += ch
        else:
            runs.append([lao, ch])
    return runs


# ----------------------------------------------------------------------------
#  Line rendering
# ----------------------------------------------------------------------------

def render_line(text, font_path, size, sec_font_path=None, bg_color=255, fg_color=0,
                lao_font_digits=False, letter_space=0.0):
    """Render one text line to a grayscale image.

    Lao runs use font_path; digits, Latin and punctuation use sec_font_path when
    it has the glyphs (the primary font otherwise). All runs share one baseline.
    With lao_font_digits, digits and punctuation use font_path too; a run with
    Latin letters keeps sec_font_path. letter_space adds a gap (in font sizes) after
    each letter with its marks, as newspapers do to fill a column.

    Returns None when this font cannot render the text faithfully (a missing
    glyph, or a cluster that draws no ink), so the caller can try another font
    instead of saving an image that doesn't match its label.
    """
    drawn = _draw_line(text, font_path, size, sec_font_path, bg_color, fg_color, lao_font_digits, letter_space)
    return drawn and _crop_line(*drawn, size, bg_color)


def _draw_line(text, font_path, size, sec_font_path=None, bg_color=255, fg_color=0,
               lao_font_digits=False, letter_space=0.0):
    """render_line() before cropping: (canvas, baseline, ascent, descent), or None."""
    if not text or text.isspace():
        return None
    sec_font_path = sec_font_path or font_path
    plan = []
    for lao, run in _script_runs(text):
        own = lao or (lao_font_digits and not any(ch.isalpha() for ch in run)
                      and font_covers(font_path, run))
        path = font_path if own else sec_font_path
        if not font_covers(path, run):
            if font_covers(font_path, run):
                path = font_path
            else:
                return None
        plan.append((lao, run, path))

    shaped = font_shapes_correctly(font_path)
    ascent, descent = _load_font(font_path, size, shaped).getmetrics()
    margin = 2 * size
    canvas_h = ascent + descent + 2 * margin
    baseline = margin + ascent

    if shaped:
        fonts = [_load_font(p, size, _HAS_RAQM) for _, _, p in plan]
        gap = letter_space * size
        if gap:
            fonts, plan = zip(*[(f, (lao, c, p)) for f, (lao, run, p) in zip(fonts, plan)
                                for c in _split_grapheme_clusters(run)])
        widths = [f.getlength(run) + gap for f, (_, run, _) in zip(fonts, plan)]
        canvas = Image.new('L', (int(sum(widths)) + 2 * margin, canvas_h), bg_color)
        draw = ImageDraw.Draw(canvas)
        x = margin
        for f, (lao, run, _), w in zip(fonts, plan, widths):
            draw.text((x, baseline), run, font=f, fill=fg_color, anchor='ls',
                      language='lo' if lao else None)
            x += w
    else:
        canvas = _render_clusters(plan, size, canvas_h, baseline, margin, bg_color, fg_color)
        if canvas is None:
            return None

    return canvas, baseline, ascent, descent


def _crop_line(canvas, baseline, ascent, descent, size, bg_color):
    """Crop to the ink horizontally and to the font's line box vertically.

    Cropping vertically to the font's ascent/descent (not to the ink) keeps the
    letter size the same whether or not a line has upper/lower marks; the
    trainer rescales every line to a fixed height. Margins are randomized.
    """
    arr = np.array(canvas)
    ink = arr < (bg_color - 55)
    cols = np.where(ink.any(axis=0))[0]
    rows = np.where(ink.any(axis=1))[0]
    if cols.size == 0:
        return None
    top = min(baseline - ascent, int(rows[0]))
    bottom = max(baseline + descent, int(rows[-1]) + 1)
    pad_v = lambda: int(round(random.uniform(0.03, 0.15) * size))
    pad_h = lambda: int(round(random.uniform(0.1, 0.6) * size))
    w, h = canvas.size
    return canvas.crop((max(0, int(cols[0]) - pad_h()), max(0, top - pad_v()),
                        min(w, int(cols[-1]) + 1 + pad_h()), min(h, bottom + pad_v())))


def _draw_cluster_and_realign(cluster, font, canvas_h, scratch_w, y_baseline, bg_color, fg_color):
    """Draw a grapheme cluster on a scratch canvas and pull runaway marks back.

    Without working shaping, some fonts (e.g. phetsarath_ot.ttf) place stacked
    marks (tone above vowel, as in 'ຂຶ້') at wild horizontal offsets. Ink islands
    that land far right of the base letter are moved back above its centre.
    """
    scratch = Image.new('L', (scratch_w, canvas_h), bg_color)
    ImageDraw.Draw(scratch).text((0, y_baseline), cluster, font=font, fill=fg_color, anchor='ls')
    s_arr = np.array(scratch)

    ink_cols = np.where(np.any(s_arr < (bg_color - 15), axis=0))[0]
    if ink_cols.size == 0:
        return scratch, s_arr

    # Contiguous horizontal ink islands (gaps > 5 px split them)
    islands = []
    start = ink_cols[0]
    for idx in range(1, len(ink_cols)):
        if ink_cols[idx] > ink_cols[idx - 1] + 5:
            islands.append((start, ink_cols[idx - 1]))
            start = ink_cols[idx]
    islands.append((start, ink_cols[-1]))

    if len(islands) > 1:
        isl0_l, isl0_r = islands[0]
        c0 = isl0_l + (isl0_r - isl0_l + 1) // 2
        recomp = np.full((canvas_h, scratch_w), bg_color, dtype=np.uint8)
        recomp[:, isl0_l:isl0_r + 1] = s_arr[:, isl0_l:isl0_r + 1]
        for isl_l, isl_r in islands[1:]:
            if isl_l - isl0_r > 15:  # runaway mark: centre it over the base
                w_i = isl_r - isl_l + 1
                t_l = max(0, c0 - w_i // 2)
                t_r = min(scratch_w - 1, t_l + w_i - 1)
                aw = t_r - t_l + 1
                recomp[:, t_l:t_r + 1] = np.minimum(recomp[:, t_l:t_r + 1], s_arr[:, isl_l:isl_l + aw])
            else:
                recomp[:, isl_l:isl_r + 1] = np.minimum(recomp[:, isl_l:isl_r + 1], s_arr[:, isl_l:isl_r + 1])
        s_arr = recomp
        scratch = Image.fromarray(s_arr)
    return scratch, s_arr


def _render_clusters(plan, size, canvas_h, baseline, margin, bg_color, fg_color):
    """Fallback renderer for fonts whose HarfBuzz output is broken.

    Draws one grapheme cluster at a time (base + marks together) so marks can't
    drift, then advances by the font's advance width plus light tracking.
    Returns None if any cluster draws no ink (its label would be wrong).
    """
    tracking = max(1, int(round(size * 0.02)))
    scratch_w = 4000  # wide enough for runaway marks before they are realigned
    pieces = []
    x = margin
    for _, run, path in plan:
        font = _load_font(path, size, False)
        space_w = font.getlength(' ') or size * 0.3
        for cluster in _split_grapheme_clusters(run):
            if cluster.isspace():
                x += space_w * len(cluster)
                continue
            scratch, s_arr = _draw_cluster_and_realign(cluster, font, canvas_h, scratch_w,
                                                       baseline, bg_color, fg_color)
            ink_cols = np.where(np.any(s_arr < (bg_color - 15), axis=0))[0]
            if ink_cols.size == 0:
                return None
            ink_l, ink_r = int(ink_cols[0]), int(ink_cols[-1]) + 1
            pieces.append((int(round(x)) - ink_l, s_arr[:, :ink_r]))
            ink_w = ink_r - ink_l
            adv = font.getlength(cluster)
            if adv < 0 or adv > max(ink_w * 2 + 15, size * 1.5):  # broken advance
                adv = ink_w + 2
            x += max(adv, ink_w + 1) + tracking

    width = int(x) + margin
    canvas = np.full((canvas_h, width), bg_color, dtype=np.uint8)
    for left, piece in pieces:
        l0 = max(0, left)
        r0 = min(width, left + piece.shape[1])
        if r0 > l0:
            canvas[:, l0:r0] = np.minimum(canvas[:, l0:r0], piece[:, l0 - left:r0 - left])
    return Image.fromarray(canvas)


def _thicker(img, share, letter=None):
    """Thicken black letters on white until the strokes are this share of the height of a letter (measured if None).

    Regular letters have about 0.15, the thick headlines of a Lao newspaper 0.20-0.24. Thicker letters stay as they are.
    """
    import cv2  # only needed from real-pages-v5 on
    ink = 255 - np.asarray(img.convert('L'))
    letters = (ink > 127).astype(np.uint8)
    if not letters.any():
        return img
    if letter is None:
        rows = np.flatnonzero(letters.any(axis=1))
        high = cv2.connectedComponentsWithStats(letters)[2][1:, cv2.CC_STAT_HEIGHT]
        letter = np.median(high[high > 0.25 * (rows[-1] - rows[0] + 1)])
    inside = cv2.distanceTransform(letters, cv2.DIST_L2, 5)
    middle = inside[(inside > 1) & (inside >= cv2.dilate(inside, np.ones((3, 3), np.uint8)))]
    grow = (share * letter - 2 * np.median(middle)) / (1 - share) if len(middle) else 0  # the letter gets higher too
    if not grow > 0:
        return img
    outside = cv2.distanceTransform(1 - letters, cv2.DIST_L2, 5)
    return Image.fromarray(255 - np.maximum(ink, 255 * (1 + grow / 2 - outside).clip(0, 1)).astype(np.uint8))


# ----------------------------------------------------------------------------
#  Number and date fields filled in with a stamp
# ----------------------------------------------------------------------------

# "ເລກທີ 026/ປປທ" and "ນະຄອນຫຼວງວຽງຈັນ, ວັນທີ 22/06/18", "... 05 JUL 2018", "... 09 ມັງກອນ 2019"
STAMPED_FIELD = re.compile(r'^(ເລກທີ|(?:[ກ-ໝະ-ໍ ]+, ?)?ວັນທີ) ?'
                           r'([0-9]{1,4}(?= ?/ ?[ກ-ຮໜໝ])|[0-9]{1,2}(?:/[0-9]{1,2}/[0-9]{2,4}| [A-Z]{3} [0-9]{4}| [ກ-ໝະ-ໍ]+ [0-9]{4})$)'
                           r'(?: ?/ ?([ກ-ຮໜໝ.]+))?$')


def _ink_columns(canvas):
    cols = np.where((np.asarray(canvas) < 200).any(axis=0))[0]
    return int(cols[0]), int(cols[-1]) + 1


def _rubber_digits(value, font_path, height, wide=False, close=False):
    """Digits as a rubber stamp prints them, each a little out of line. Returns (image, baseline).

    Most stamps have narrow digits, far apart. The wide ones have a 0 as wide as it is high, like the letter O,
    and the digits can touch. close is for dates like 05 JUL 2018: narrow letters that nearly touch in the month and
    in the year, with the two digits of the day further apart.
    """
    zero = _load_font(font_path, 100, False).getbbox('0', anchor='ls')
    font = _load_font(font_path, max(8, round(100 * height / -zero[1])), False)
    if wide:
        stretch, step, space = random.uniform(1.2, 1.7), 0, random.uniform(0.42, 0.62)
    elif close:
        stretch, step, space = random.uniform(0.45, 0.62), 0, random.uniform(0.48, 0.56)
    else:
        stretch, step, space = random.uniform(0.6, 0.9), random.uniform(0.55, 1.0 if '/' in value else 0.85) * height, 0.55
    pieces, x, last = [], height, 0
    for i, ch in enumerate(value):
        if ch == ' ':
            x += random.uniform(0.15, 0.6) * height if close else 0.5 * step
            continue
        if close and i == 1:
            x += random.uniform(0.1, 0.4) * height
        width = font.getlength(ch) * stretch
        x += max(0, space * (last + width) - step) if last else 0  # narrow digits never touch
        last = width
        glyph = Image.new('L', (3 * font.size, 3 * font.size), 255)
        ImageDraw.Draw(glyph).text((1.5 * font.size, 2 * font.size), ch, font=font, fill=0, anchor='ms')
        glyph = glyph.rotate(random.gauss(0, 1.5), resample=Image.BICUBIC, fillcolor=255)
        glyph = glyph.resize((max(1, round(glyph.width * stretch)), glyph.height), Image.LANCZOS)
        x += random.uniform(0.1, 0.6) * step if ch == '/' else 0
        pieces.append((round(x - glyph.width / 2), round(random.gauss(0, 0.03) * height), glyph))
        x += step * (random.uniform(1.1, 1.6) if ch == '/' else 1)
    left = min(l for l, _, _ in pieces)
    canvas = Image.new('L', (max(l + g.width for l, _, g in pieces) - left, 3 * font.size + round(height)), 255)
    for l, dy, glyph in pieces:
        layer = Image.new('L', canvas.size, 255)
        layer.paste(glyph, (l - left, round(height / 2) + dy))
        canvas = ImageChops.darker(canvas, layer)
    return canvas, 2 * font.size + round(height / 2)


def _uneven_ink(img):
    """Stamp ink with weak and empty spots."""
    w, h = img.size
    cell = max(2, h // 40)
    spots = Image.fromarray(np.random.randint(0, 256, (h // cell + 2, w // cell + 2), dtype=np.uint8))
    side = Image.fromarray(np.random.randint(140, 256, (2, 4), dtype=np.uint8))  # one side is often weaker
    spots, side = (np.asarray(i.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255 for i in (spots, side))
    ink = 1 - np.asarray(img, dtype=np.float32) / 255
    return Image.fromarray((255 * (1 - ink * (spots * 1.6 + 0.35).clip(0, 1) * side)).astype(np.uint8))


def render_stamped(text, font_path, size, sec_font_path, stamp_fonts, lao_stamp_fonts, wide_share=0.0,
                   form_share=0.0, month_share=0.0):
    """Draw a number or date field as a form filled in with a stamp.

    The words are printed, the value is stamped above a dotted or solid line. Sizes are measured on 16 fields of
    4 real laws, in heights of a printed consonant: typed stamps are 1.5-2.1 high, rubber stamps 1.7-3.9, and their
    lower edge is 0.1 below to 1 above the baseline. wide_share of the rubber-stamped numbers have wide, round digits,
    often above long dashes. form_share of the dates like 22/06/18 are on a form that has its own two slashes between
    the dots, mostly in thick, smudged letters. month_share of the dates like 05 JUL 2018 have close letters, and some
    of them are high above the line.
    Returns (printed layer, stamp layer, label), both layers black on white, or None if the text is no such field or
    the font cannot draw it. The label has no dots and no space around "/", as in the benchmark labels.
    """
    field = STAMPED_FIELD.match(text)
    if not field:
        return None
    head, value, tail = field.groups()
    words = [_draw_line(t, font_path, size, sec_font_path) for t in ([head, '/' + tail] if tail else [head])]
    if not all(words):
        return None
    letter = -_load_font(font_path, size, False).getbbox('ນ', anchor='ls')[1]

    is_date, lao_month, wide = tail is None, any(_is_lao(ch) for ch in value), False
    form = form_share and re.fullmatch('[0-9]{2}/[0-9]{2}/[0-9]{2}', value) and random.random() < form_share
    close = month_share and re.search('[A-Z]', value) and random.random() < month_share
    if form_share and random.random() < (0.8 if form else 0.1):
        share = random.uniform(0.19, 0.25)
        words = [(_thicker(w[0], share, letter), *w[1:]) for w in words]
    if not (form or close) and (lao_month or random.random() < (0.15 if is_date else 0.4)):  # typed letters
        height = random.uniform(1.4, 1.9 if is_date else 2.3) * letter
        digits = random.choice([f for f in stamp_fonts if _is_bold(f)] or stamp_fonts)
        zero = _load_font(digits, 100, False).getbbox('0', anchor='ls')
        drawn = _draw_line(value, random.choice(lao_stamp_fonts), max(8, round(100 * height / -zero[1])), digits)
        if not drawn:
            return None
        stamp, stamp_base = drawn[:2]
        dotted = random.random() < 0.8
    else:
        wide = wide_share > 0 and not is_date and random.random() < wide_share
        if wide or close:  # these stamps have plain letters without serifs
            stamp_fonts = [f for f in stamp_fonts if re.search('Arimo|Carlito', os.path.basename(f))] or stamp_fonts
        height = random.uniform(1.6, 2.5) * letter if is_date or wide else random.uniform(1.8, 3.9) * letter
        stamp, stamp_base = _rubber_digits(value, random.choice(stamp_fonts), height, wide, close)
        stamp = _uneven_ink(stamp)
        dotted = form or random.random() < (0.9 if wide else 0.6 if close else 0.3)
    raised = (random.uniform(-0.1, 0.7) if is_date or wide else random.uniform(0.2, 1.0)) * letter
    if close:
        raised = (random.uniform(0.7, 2.2) if random.random() < 0.35 else random.uniform(-0.4, 0.7)) * letter

    s0, s1 = _ink_columns(stamp)
    h0, h1 = _ink_columns(words[0][0])
    before, after = random.uniform(0.1, 1.2) * letter, random.uniform(-0.3, 2.5) * letter
    if form:
        before = random.uniform(0.5, 3) * letter
    blank0 = h1 - h0 + round(random.uniform(0.05, 0.6) * letter)
    blank1 = blank0 + max(round(before + s1 - s0 + after), 2 * letter)
    up = round(max(words[0][1], raised + stamp_base)) + 2
    down = max([w[0].height - w[1] for w in words] + [round(stamp.height - stamp_base - raised)]) + 2
    t0, t1 = _ink_columns(words[1][0]) if tail else (0, 0)
    tail_x = blank1 + round(random.uniform(0.0, 0.7) * letter)
    margin = size
    width = 2 * margin + max(tail_x + t1 - t0, blank1, blank0 + round(before) + s1 - s0)
    printed, stamped = Image.new('L', (width, up + down), 255), Image.new('L', (width, up + down), 255)

    printed.paste(words[0][0].crop((h0, 0, h1, words[0][0].height)), (margin, up - words[0][1]))
    if tail:
        printed.paste(words[1][0].crop((t0, 0, t1, words[1][0].height)), (margin + tail_x, up - words[1][1]))
    draw = ImageDraw.Draw(printed)
    slashes = []
    if form:  # printed near the stamped slashes, which are at about 0.28 and 0.72 of the stamp
        shift, thick = random.uniform(-0.5, 0.5) * letter, random.uniform(0.12, 0.2) * letter
        slashes = [blank0 + round(before) + (s1 - s0) * part + shift + random.uniform(-0.15, 0.15) * letter for part in (0.28, 0.72)]
        for x in slashes:
            draw.line([margin + x - 0.15 * letter, up + 0.15 * letter, margin + x + 0.15 * letter, up - 0.7 * letter],
                      fill=0, width=max(1, round(thick)))
    if dotted:
        dot, step, x = random.uniform(0.09, 0.17) * letter, random.uniform(0.3, 0.55) * letter, blank0
        long = random.choices([1, 2.2], [4, 1])[0]  # dots or short dashes
        step *= long
        if form:  # dots that nearly touch
            step = dot * long * random.uniform(1.1, 1.6)
        if wide and random.random() < 0.7:  # long dashes
            long = random.uniform(3, 5)
            step = dot * long + random.uniform(0.12, 0.3) * letter
        while x + dot * long <= blank1:
            box = [margin + x, up - dot, margin + x + dot * long, up]
            if not any(abs(x + dot * long / 2 - s) < 0.3 * letter for s in slashes):
                (draw.ellipse if long == 1 else draw.rectangle)(box, fill=0)
            x += step
    else:
        y = up + random.uniform(0.0, 0.35) * letter
        draw.rectangle([margin + blank0, y, margin + blank1, y + max(1, random.uniform(0.05, 0.1) * letter)], fill=0)
    stamped.paste(stamp.crop((s0, 0, s1, stamp.height)), (margin + blank0 + round(before), round(up - raised - stamp_base)))
    return printed, stamped, f'{head} {value}' + (f'/{tail}' if tail else '')


# ----------------------------------------------------------------------------
#  Circled numbers ①-⑳ and Lao letters in circles
# ----------------------------------------------------------------------------

CIRCLED = ''.join(chr(c) for c in range(0x2460, 0x2474))
# Maths books count with ກ, ຂ, ຄ ... in circles too. Unicode has no such signs, so the label is the plain letter.
CIRCLES_TO_LETTERS = str.maketrans(CIRCLED, 'ກຂຄງຈສຊຍດຕຖທນບປຜຝພຟມ')


def _circled(sign, diameter, digit_height, font_path, line):
    """A number or letter in a circle, black on white: a thin circle, or a full disc with a white sign if line is 0."""
    if len(sign) > 1:
        digit_height = min(digit_height, 0.45 * diameter)
    k = 4  # drawn 4 times larger, so that the thin line stays smooth
    d, c = round(k * diameter), round(k * diameter) / 2 + k
    img = Image.new('L', (d + 2 * k, d + 2 * k), 255)
    draw = ImageDraw.Draw(img)
    draw.ellipse([k, k, k + d, k + d], fill=255 if line else 0, outline=0, width=max(1, round(k * line)))
    zero = _load_font(font_path, 100, False).getbbox('0' if sign.isdigit() else 'ນ', anchor='ls')
    font = _load_font(font_path, max(8, round(100 * k * digit_height / -zero[1])), False)
    draw.text((c, c + k * digit_height / 2), sign, font=font, fill=0 if line else 255, anchor='ms')
    side = round(img.width / k)
    return img.resize((side, side), Image.LANCZOS)


def render_circled(text, font_path, size, sec_font_path, lao_font_digits=False, letter_space=0.0, colour=True, letters=False):
    """Draw a line with ①-⑳, which few fonts have, as Lao textbooks print them.

    Sizes are measured on 26 lines of 3 textbooks, in font sizes: the circle is 0.8-1.2 wide with its centre about
    0.3 above the baseline, the number is 0.4-0.55 of the circle high, and the text starts 0.3-0.8 after it.
    Returns (printed layer, layer with the colour discs or None), both black on white, or None if the font cannot draw
    the text. Without colour the discs are black and in the printed layer. letters draws ກ for ①, ຂ for ② and so on,
    mostly in thin circles of 0.65-1.0, as in 4 lines of a maths book.
    """
    parts = [p.strip() for p in re.split(f'([{CIRCLED}])', text) if p.strip()]
    # The books print a long minus sign; the label has "-"
    lines = [None if p in CIRCLED else _draw_line(re.sub(r'(?<=[0-9]) - (?=[0-9])', ' \u2212 ', p), font_path, size, sec_font_path,
                                                  lao_font_digits=lao_font_digits, letter_space=letter_space) for p in parts]
    first = next((l for l in lines if l), None)
    if first is None or any(l is None and p not in CIRCLED for p, l in zip(parts, lines)):
        return None
    canvas, baseline, ascent, descent = first  # the same height and baseline for every part
    diameter = (random.uniform(0.65, 1.0) if letters else random.uniform(0.8, 1.2)) * size
    digit_height = random.uniform(0.4, 0.55) * diameter
    centre = baseline - random.uniform(0.25, 0.37) * size
    after, between = random.uniform(0.3, 0.8) * size, random.uniform(0.6, 2.6) * size
    disc = random.random() < (0.2 if letters else 0.6)
    line = 0 if disc else max(1, random.uniform(0.025, 0.06) * diameter)
    digit_font = sec_font_path if sec_font_path and font_covers(sec_font_path, '0123456789') else font_path

    pieces, x = [], size
    for part, drawn in zip(parts, lines):
        if drawn is None:
            x += between if pieces else 0
            sign = part.translate(CIRCLES_TO_LETTERS) if letters else str(CIRCLED.index(part) + 1)
            circle = _circled(sign, diameter, digit_height, font_path if letters else digit_font, line)
            pieces.append((True, circle, (round(x), round(centre - circle.height / 2))))
            x += diameter + after
        else:
            left, right = _ink_columns(drawn[0])
            pieces.append((False, drawn[0].crop((left, 0, right, canvas.height)), (round(x), 0)))
            x += right - left
    printed, discs = (Image.new('L', (round(x) + size, canvas.height), 255) for _ in range(2))
    for is_circle, piece, place in pieces:
        (discs if is_circle else printed).paste(piece, place)
    if disc and colour:
        return printed, discs
    return _crop_line(ImageChops.darker(printed, discs), baseline, ascent, descent, size, 255), None


# ============================================================================
#  Augmentation Pipeline
# ============================================================================

def add_gaussian_noise(img, intensity=0.05):
    """Add Gaussian noise to image."""
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, intensity * 255, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def add_salt_pepper_noise(img, amount=0.02):
    """Add salt-and-pepper noise."""
    arr = np.array(img, dtype=np.uint8)
    # Salt
    n_salt = int(amount * arr.size * 0.5)
    coords = tuple(np.random.randint(0, d, n_salt) for d in arr.shape)
    arr[coords] = 255
    # Pepper
    n_pepper = int(amount * arr.size * 0.5)
    coords = tuple(np.random.randint(0, d, n_pepper) for d in arr.shape)
    arr[coords] = 0
    return Image.fromarray(arr)


def add_blur(img, radius=1.0):
    """Apply Gaussian blur."""
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def _background_level(img):
    """Median of the border pixels: the paper colour to fill new areas with."""
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return int(np.median(border))


def random_rotation(img, max_angle=2.0):
    """Slight random rotation (skew), filled with the image's own background.

    The angle is capped so the line's vertical drift is at most its own height:
    a long line rotated by a few degrees would otherwise become mostly empty
    space and shrink the text when the trainer rescales it to a fixed height.
    """
    return img.rotate(_skew_angle(img.size, max_angle), resample=Image.BICUBIC, expand=True,
                      fillcolor=_background_level(img))


def _slant(img, degrees):
    """Lean the letters to the right. Lao newspapers make their italic this way, from an upright font."""
    t = math.tan(math.radians(degrees))
    w, h = img.size
    return img.transform((w + math.ceil(t * h), h), Image.AFFINE, (1, t, -t * h, 0, 1, 0), resample=Image.BICUBIC, fillcolor=255)


def _skew_angle(size, max_angle):
    w, h = size
    max_angle = min(max_angle, math.degrees(math.atan(h / max(w, 1))))
    return random.uniform(-max_angle, max_angle)


def random_scale(img, scale_range=(0.9, 1.1)):
    """Random scale."""
    scale = random.uniform(*scale_range)
    w, h = img.size
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    return img.resize((new_w, new_h), Image.BILINEAR)


def random_erosion_dilation(img, prob=0.3):
    """Simulate ink thickness variation (bleed) via morphological erosion."""
    if random.random() > prob:
        return img
    # Only apply MinFilter (erosion of bright background / thickening of dark ink)
    # to prevent erasing delicate Lao combining marks (tone marks, top vowels).
    return img.filter(ImageFilter.MinFilter(3))


def random_brightness_contrast(img, brightness_range=(-20, 20), contrast_range=(0.8, 1.2)):
    """Random brightness and contrast adjustment."""
    arr = np.array(img, dtype=np.float32)
    # Contrast
    contrast = random.uniform(*contrast_range)
    arr = (arr - 127.5) * contrast + 127.5
    # Brightness
    brightness = random.uniform(*brightness_range)
    arr += brightness
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def random_perspective(img, distortion=0.05):
    """Slight perspective distortion."""
    w, h = img.size
    d = distortion * min(w, h)
    pts1 = [(0, 0), (w, 0), (w, h), (0, h)]
    pts2 = [
        (random.uniform(0, d), random.uniform(0, d)),
        (w - random.uniform(0, d), random.uniform(0, d)),
        (w - random.uniform(0, d), h - random.uniform(0, d)),
        (random.uniform(0, d), h - random.uniform(0, d)),
    ]
    # Find perspective coefficients
    coeffs = _find_perspective_coeffs(pts2, pts1)
    return img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC,
                         fillcolor=_background_level(img))


def _find_perspective_coeffs(src, dst):
    """Compute perspective transform matrix."""
    matrix = []
    for s, d in zip(src, dst):
        matrix.append([d[0], d[1], 1, 0, 0, 0, -s[0]*d[0], -s[0]*d[1]])
        matrix.append([0, 0, 0, d[0], d[1], 1, -s[1]*d[0], -s[1]*d[1]])
    A = np.array(matrix, dtype=np.float64)
    B = np.array([c for p in src for c in p], dtype=np.float64)
    try:
        res = np.linalg.solve(A, B)
        return tuple(res.flatten())
    except np.linalg.LinAlgError:
        return (1, 0, 0, 0, 1, 0, 0, 0)


def add_background_texture(img, prob=0.3):
    """Add subtle paper-like background texture."""
    if random.random() > prob:
        return img
    arr = np.array(img, dtype=np.float32)
    # Generate low-frequency noise as paper texture
    texture = np.random.normal(0, 5, arr.shape).astype(np.float32)
    arr = np.clip(arr + texture, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def augment_image(img, noise_prob=0.3, blur_prob=0.3, augment_prob=0.5,
                  noise_intensity=0.04, blur_radius=0.9,
                  brightness_max=20.0, contrast_max=0.2, morph_prob=0.3,
                  rotation_max_angle=1.5):
    """Apply random augmentations to an image."""
    # Always-optional augmentations
    if rotation_max_angle > 0 and random.random() < augment_prob:
        img = random_rotation(img, max_angle=rotation_max_angle)
    if random.random() < augment_prob:
        img = random_brightness_contrast(img, 
              brightness_range=(-brightness_max, brightness_max),
              contrast_range=(1.0 - contrast_max, 1.0 + contrast_max))
    if random.random() < augment_prob * 0.5:
        img = random_perspective(img, distortion=0.03)
    if random.random() < augment_prob * 0.5:
        img = random_scale(img, scale_range=(0.93, 1.07))
    if random.random() < augment_prob * morph_prob:
        img = random_erosion_dilation(img, prob=1.0)
    if random.random() < augment_prob * 0.5:
        img = add_background_texture(img, prob=1.0)

    # Noise
    if random.random() < noise_prob:
        if random.random() > 0.5:
            # Vary slightly around target intensity
            intensity = random.uniform(noise_intensity * 0.5, noise_intensity * 1.5)
            img = add_gaussian_noise(img, intensity=intensity)
        else:
            amount = random.uniform(noise_intensity * 0.2, noise_intensity * 0.8)
            img = add_salt_pepper_noise(img, amount=amount)

    # Blur
    if random.random() < blur_prob:
        radius = random.uniform(blur_radius * 0.5, blur_radius * 1.5)
        img = add_blur(img, radius=radius)

    return img


# ============================================================================
#  Real-World-Calibrated Augmentation Functions (Phase 2)
# ============================================================================

def add_jpeg_artifacts(img, quality_range=(65, 90)):
    """
    Simulate JPEG scan compression artifacts by re-encoding at a random quality.
    This introduces blocking, ringing, and chroma subsampling noise that matches
    real scanned document JPEG characteristics.
    """
    import io as _io
    quality = random.randint(*quality_range)
    buf = _io.BytesIO()
    # Convert to RGB for JPEG (JPEG requires 3-channel for authentic artifact simulation)
    rgb = img.convert('RGB')
    rgb.save(buf, format='JPEG', quality=quality, optimize=True)
    buf.seek(0)
    return Image.open(buf).convert('L')


def add_uneven_illumination(img, max_gradient=0.12):
    """
    Simulate scanner light falloff by applying a smooth brightness gradient.
    Real scanners have slightly uneven illumination (edges darker or lighter
    than the centre). Uses a bilinear gradient in a random direction.
    max_gradient: maximum relative brightness change across the image (0.12 = 12%).
    """
    w, h = img.size
    arr = np.array(img, dtype=np.float32)

    # Random gradient direction and magnitude
    direction = random.choice(['left-right', 'right-left', 'top-bottom', 'bottom-top',
                               'radial-center', 'radial-edge'])
    magnitude = random.uniform(max_gradient * 0.3, max_gradient)

    if direction in ('left-right', 'right-left'):
        grad = np.linspace(0, 1, w, dtype=np.float32)
        if direction == 'right-left':
            grad = grad[::-1]
        gradient = np.tile(grad, (h, 1))
    elif direction in ('top-bottom', 'bottom-top'):
        grad = np.linspace(0, 1, h, dtype=np.float32)
        if direction == 'bottom-top':
            grad = grad[::-1]
        gradient = np.tile(grad[:, None], (1, w))
    else:
        # Radial gradient
        cx, cy = w / 2, h / 2
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        gradient = dist / (dist.max() + 1e-9)
        if direction == 'radial-center':
            gradient = 1 - gradient

    # Apply: gradient shifts toward white (255) or away, scaled by pixel brightness
    # so reflective white paper experiences falloff while dark ink remains dark.
    shift = (gradient - 0.5) * magnitude * 255 * (arr / 255.0)
    arr = np.clip(arr + shift, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def add_colored_ink(img, color='red', fg_threshold=100):
    """
    Convert grayscale ink to a specified color (red, blue, dark-green, dark-gray).
    Background remains white/light. This simulates colored stamp ink, official
    document header colors, and colored signature lines common in Lao admin docs.
    """
    COLOR_MAP = {
        'red':        (180, 20,  20),
        'dark-red':   (140, 10,  10),
        'blue':       (20,  40,  180),
        'dark-blue':  (10,  20,  120),
        'dark-green': (10,  100, 30),
        'dark-gray':  (50,  50,  50),
    }
    target_rgb = COLOR_MAP.get(color, (0, 0, 0))
    arr_gray = np.array(img, dtype=np.float32)

    # Create RGB output starting from white
    out = np.ones((arr_gray.shape[0], arr_gray.shape[1], 3), dtype=np.float32) * 255

    # Ink mask: dark pixels in grayscale become the target color
    ink_mask = arr_gray < fg_threshold
    # Blend: darkest ink → target color; lighter ink → lighter tint of target
    alpha = np.clip((fg_threshold - arr_gray) / fg_threshold, 0, 1)  # 0=bg, 1=darkest
    for c, val in enumerate(target_rgb):
        out[:, :, c] = np.where(
            ink_mask,
            val * alpha + 255 * (1 - alpha),  # blend from white to target color
            arr_gray  # background: keep original gray
        )
    # Grayscale the final output (OCR models train on L-mode)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)).convert('L')


def add_real_paper_texture(img, bg_mean=252.8, bg_std=6.4, texture_scale=1.0):
    """
    Add realistic paper grain texture calibrated from real-world measurements.
    Uses a Perlin-like approximation (sum of scaled Gaussian noise) to simulate
    the low-frequency variation of real paper rather than pure white noise.

    bg_mean: mean background brightness of real paper (from Phase 1: 252.8)
    bg_std:  std of real paper background (from Phase 1: 6.4)
    """
    w, h = img.size
    arr = np.array(img, dtype=np.float32)

    # Low-frequency base texture (paper grain)
    # Multiple scales to create realistic grain
    texture = np.zeros((h, w), dtype=np.float32)
    for scale in [4, 8, 16]:
        sh, sw = max(1, h // scale), max(1, w // scale)
        low_freq = np.random.normal(0, bg_std * 0.5, (sh, sw))
        # Upscale via PIL for smooth interpolation
        low_pil = Image.fromarray(low_freq.astype(np.float32)).resize((w, h), Image.BILINEAR)
        texture += np.array(low_pil)

    texture = texture / 3.0  # average across scales

    # Only apply texture to background regions (bright pixels)
    bg_mask = arr > 200
    bg_current_mean = arr[bg_mask].mean() if bg_mask.any() else 255.0
    # Shift background toward real paper mean
    mean_shift = bg_mean - bg_current_mean
    arr = np.where(bg_mask, arr + mean_shift + texture * texture_scale, arr)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def add_scan_noise_profile(img, noise_sigma=11.75, noise_prob=0.7):
    """
    Apply noise calibrated from real scan measurements (Phase 1: σ=11.748).
    Uses a mix of Gaussian and correlated noise to match scan sensor characteristics,
    which differ from pure i.i.d. Gaussian noise in synthetic generation.
    """
    if random.random() > noise_prob:
        return img

    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape

    # 70% Gaussian, 30% correlated (row/column sensor noise)
    if random.random() < 0.7:
        noise = np.random.normal(0, noise_sigma, (h, w)).astype(np.float32)
    else:
        # Correlated noise: row-wise and column-wise sensor drift
        row_noise = np.random.normal(0, noise_sigma * 0.5, (h, 1))
        col_noise = np.random.normal(0, noise_sigma * 0.5, (1, w))
        pixel_noise = np.random.normal(0, noise_sigma * 0.5, (h, w))
        noise = (row_noise + col_noise + pixel_noise).astype(np.float32)

    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ============================================================================
#  Augmentation Presets (Phase 2)
# ============================================================================

# Each preset is a dict of keyword arguments for augment_image() plus
# extra flags consumed by apply_preset_augmentation().
_AUGMENTATION_PRESETS = {
    'clean': {
        '_description': 'Clean synthetic output — no augmentation (baseline)',
        'noise_prob': 0.0, 'blur_prob': 0.0, 'augment_prob': 0.0,
        'noise_intensity': 0.0, 'blur_radius': 0.0,
        'brightness_max': 0.0, 'contrast_max': 0.0, 'morph_prob': 0.0,
        # Extra real-world augmentation flags
        'jpeg_quality_range': None,
        'uneven_illumination_prob': 0.0,
        'colored_ink_prob': 0.0,
        'paper_texture_prob': 0.0,
        'bg_mean': 255.0, 'bg_std': 0.0,
        'rotation_max_angle': 0.0,
    },
    'scan-mild': {
        '_description': 'Light scan degradation — good quality scanned documents',
        'noise_prob': 0.5, 'blur_prob': 0.2, 'augment_prob': 0.4,
        'noise_intensity': 0.025, 'blur_radius': 0.5,
        'brightness_max': 10.0, 'contrast_max': 0.1, 'morph_prob': 0.15,
        'jpeg_quality_range': [80, 92],
        'uneven_illumination_prob': 0.2,
        'colored_ink_prob': 0.01,
        'paper_texture_prob': 0.4,
        'bg_mean': 250.0, 'bg_std': 4.0,
        'rotation_max_angle': 2.0,
    },
    'scan-heavy': {
        '_description': 'Heavy scan degradation — aged/low-quality scanned documents',
        'noise_prob': 0.85, 'blur_prob': 0.6, 'augment_prob': 0.7,
        'noise_intensity': 0.07, 'blur_radius': 1.5,
        'brightness_max': 30.0, 'contrast_max': 0.35, 'morph_prob': 0.4,
        'jpeg_quality_range': [50, 75],
        'uneven_illumination_prob': 0.5,
        'colored_ink_prob': 0.03,
        'paper_texture_prob': 0.7,
        'bg_mean': 240.0, 'bg_std': 12.0,
        'rotation_max_angle': 5.0,
    },
    'real-match': {
        '_description': 'Parameters calibrated from Phase 1 analysis of 50 real Lao document lines',
        # Calibrated from analyze_real_data.py output
        'noise_prob': 0.70,
        'blur_prob': 0.20,           # Real docs are sharp (all 50 classified as sharp)
        'augment_prob': 0.60,
        'noise_intensity': 0.0461,   # σ=11.75 / 255 = 0.0461
        'blur_radius': 0.0,          # Real images are uniformly sharp
        'brightness_max': 3.5,       # Controlled brightness range to keep text contrast sharp
        'contrast_max': 0.138,       # Calibrated from contrast gap
        'morph_prob': 0.15,          # Reduced probability so thin diacritics stay crisp
        'jpeg_quality_range': [65, 90],
        'uneven_illumination_prob': 0.30,
        'colored_ink_prob': 0.02,    # 1/50 = 2% red ink
        'paper_texture_prob': 0.50,
        'bg_mean': 252.8,            # Real paper mean background (Phase 1)
        'bg_std': 6.4,               # Real paper std (Phase 1)
        'rotation_max_angle': 3.96,  # Calibrated from skew range ±1.97°
    },
    'doc-scan': {
        '_description': 'Deskewed 300-DPI office scans: clean paper, straight, cropped to the ink',
        'noise_prob': 0.2, 'blur_prob': 0.2, 'augment_prob': 0.3,
        'noise_intensity': 0.01, 'blur_radius': 0.5,
        'brightness_max': 3.0, 'contrast_max': 0.1, 'morph_prob': 0.3,
        'jpeg_quality_range': [80, 95],
        'uneven_illumination_prob': 0.05,
        'colored_ink_prob': 0.0,
        'paper_texture_prob': 0.0,
        'bg_mean': 255.0, 'bg_std': 0.0,
        'rotation_max_angle': 0.6,
        'tight_crop': True,
    },
    'real-pages': {
        '_description': 'Digital pages, black-and-white scans and soft scans, as measured on 1,456 real Lao lines',
        'noise_prob': 0.0, 'blur_prob': 0.0, 'augment_prob': 0.0,
        'noise_intensity': 0.0, 'blur_radius': 0.0,
        'brightness_max': 0.0, 'contrast_max': 0.0, 'morph_prob': 0.0,
        'looks': {'digital': 50, 'bw-scan': 25, 'soft-scan': 25},  # see add_page_look()
        'font_size': (42, 64),       # real 300-DPI crops are 65-91 px high
        'bold_share': 0.15,
        'letter_space_prob': 0.12,
    },
}
_AUGMENTATION_PRESETS['real-pages-v2'] = {
    **_AUGMENTATION_PRESETS['real-pages'],
    '_description': 'real-pages with stamped numbers and dates, more white letters on a colour, and some smaller letters',
    'stamped_share': 0.8,        # of the lines that are a number or date field, see STAMPED_FIELD
    'white_share': 0.10,         # of the digital lines, so 5% of all; real-pages has 1.5%, the newspaper about 6%
    'loose_share': 0.10,
}
_AUGMENTATION_PRESETS['real-pages-v3'] = {
    **_AUGMENTATION_PRESETS['real-pages-v2'],
    '_description': 'real-pages-v2 without lines too narrow to read',
    'steps_per_char': 1.2,       # real lines have at least about 1.2; in real-pages-v2 2% of the lines had under 1
}
_AUGMENTATION_PRESETS['real-pages-v4'] = {
    **_AUGMENTATION_PRESETS['real-pages-v3'],
    '_description': 'real-pages-v3 with italic lines, headlines in colour, wide number stamps, and one … for a row of dots',
    'wide_stamp_share': 0.5,     # of the rubber-stamped numbers; about half of 24 real ones were wide
    'dot_rows': True,            # see _dots_as_one_sign()
    'italic_share': 0.04,        # 6 of 500 newspaper lines are italic; more here, so that every letter is seen often
    'headline_share': 0.05,      # of the digital lines; 6 of 500 newspaper lines
}
_AUGMENTATION_PRESETS['real-pages-v5'] = {
    **_AUGMENTATION_PRESETS['real-pages-v4'],
    '_description': 'real-pages-v4 with very thick letters, date forms with printed slashes, close month stamps, and Lao letters in circles',
    'thick_share': 0.12,         # of the digital lines; 15% of 500 newspaper and 5% of 500 textbook lines
    'date_form_share': 0.4,      # of the stamped dates like 22/06/18; 9 of 26 real ones
    'month_stamp_share': 0.8,    # of the stamped dates like 05 JUL 2018
    'circled_letter_share': 0.35,  # of the lines with ①-⑳, drawn and labelled with ກ, ຂ, ຄ ... instead
}


_BASE_AUG_KEYS = ('noise_prob', 'blur_prob', 'augment_prob', 'noise_intensity',
                  'blur_radius', 'brightness_max', 'contrast_max', 'morph_prob')


def preset_base_params(preset_name):
    """The augment_image() keyword arguments a preset sets."""
    p = _AUGMENTATION_PRESETS[preset_name]
    return {k: p[k] for k in _BASE_AUG_KEYS}


def apply_preset_augmentation(img, preset_name, stamp=None, text=''):
    """
    Apply a named augmentation preset to a PIL image.
    Runs base augment_image() first (without rotation), then the real-world
    augmentations, then one final rotation with the preset's angle.
    """
    if preset_name not in _AUGMENTATION_PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. "
                         f"Choose from: {list(_AUGMENTATION_PRESETS.keys())}")
    img = augment_image(img, rotation_max_angle=0, **preset_base_params(preset_name))
    return apply_realworld_augmentations(img, preset_name, stamp, text)


def crop_to_ink(img):
    """Crop to the ink with a small random margin, as line crops from a scanned page are."""
    return img.crop(_ink_crop_box(img))


def _ink_crop_box(img):
    a = np.array(img.convert('L'), dtype=float)
    ink = a < np.percentile(a, 90) - 70
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    if rows.size == 0:
        return 0, 0, img.width, img.height
    h = rows[-1] - rows[0] + 1
    pad = lambda lo, hi: int(round(random.uniform(lo, hi) * h))
    return (max(0, int(cols[0]) - pad(0.1, 0.35)), max(0, int(rows[0]) - pad(0.06, 0.18)),
            min(img.width, int(cols[-1]) + 1 + pad(0.1, 0.35)),
            min(img.height, int(rows[-1]) + 1 + pad(0.06, 0.18)))


def _jpeg(img, lo, hi):
    import io as _io
    buf = _io.BytesIO()
    img.save(buf, format='JPEG', quality=random.randint(lo, hi))
    return Image.open(buf).convert('RGB')


def _steps_needed(text):
    """Fewest CTC steps that can spell text: one per character, plus a blank between two equal ones."""
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))


def _too_narrow(img, text, preset_name):
    """True if a recognizer (48 px high, one step per 8 px) has too few steps for text; only for presets with steps_per_char."""
    return ('steps_per_char' in _AUGMENTATION_PRESETS.get(preset_name, {})
            and 48 * img.width // img.height // 8 < _steps_needed(text))


def add_page_look(img, looks, stamp=None, white_share=0.03, loose_share=0.0, min_steps=0, disc=False,
                  italic_share=0.0, headline_share=0.0, thick_share=0.0):
    """Give a clean black-on-white line one of three looks of real Lao pages, in colour.

    stamp        a second layer of the same size, printed in red over the line (black in some black-and-white scans)
    disc         the second layer is the colour disc of ①-⑳, not a stamp
    white_share  share of the digital lines with white letters on a colour
    loose_share  share of the lines with empty space above and below, which makes the letters smaller at 48 px
    italic_share    share of the lines, without stamp or disc, whose letters lean 12-20 degrees to the right
    headline_share  share of the digital lines with thick letters in a colour on white
    thick_share     share of the digital lines with very thick letters; half of the headlines and white letters have them
    min_steps    the empty space leaves the line at least this many recognizer steps (8 px each at 48 px high); 0 = no limit

    digital    textbook and newspaper PDFs: clean, dark grey ink; a few lines on a tint or white on a colour
    bw-scan    black-and-white scans, as many laws are: jagged edges, pure white paper
    soft-scan  grey or colour scans of office papers: soft edges, grey ink, sometimes light blue paper
    """
    look = random.choices(list(looks), list(looks.values()))[0]
    near = lambda color, d: np.array([min(255, max(0, c + random.randint(-d, d))) for c in color], dtype=np.float32)
    layers = [img.convert('L')] + ([stamp] if stamp is not None else [])
    if italic_share and stamp is None and random.random() < italic_share:
        layers = [_slant(layers[0], random.uniform(12, 20))]
    if look != 'digital':
        angle = _skew_angle(img.size, 0.7)
        layers = [l.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=_background_level(l)) for l in layers]
    box = _ink_crop_box(ImageChops.darker(*layers) if stamp is not None else layers[0])
    layers = [l.crop(box) for l in layers]
    if loose_share and random.random() < loose_share:
        w, h = layers[0].size
        room = [random.uniform(0, 0.5) * h for _ in range(2)]
        if min_steps and sum(room) > 0:
            spare = max(0, 48 / 8 * w / min_steps - h)
            room = [r * min(1, spare / sum(room)) for r in room]
        room = [round(r) for r in room]
        layers = [ImageOps.expand(l, (0, room[0], 0, room[1]), fill=255) for l in layers]
    w, h = layers[0].size
    ink, paper = near((35, 31, 32), 4), near((255, 255, 255), 0)
    if look == 'digital':
        shares = [white_share, 0.05, 0.02, 0.08, 0.85 - white_share - headline_share, headline_share]
        if stamp is not None:  # letterheads are dark letters on white paper
            shares[:3], shares[5] = [0, 0, 0], 0
        kind = random.choices(['white letters', 'tint', 'colour', 'black', 'grey', 'headline'], shares)[0]
        thick = (thick_share and stamp is None
                 and random.random() < (0.5 if kind in ('white letters', 'headline') else thick_share))
        if thick:
            layers = [_thicker(layers[0], random.uniform(0.19, 0.245))]
        if kind == 'white letters':
            if loose_share and not thick and random.random() < 0.5:  # headlines on a colour are bold
                layers = [l.filter(ImageFilter.MinFilter(3)) for l in layers]
            ink, paper = paper, near(random.choice([(238, 33, 38), (46, 171, 225), (0, 173, 239), (0, 140, 123), (245, 130, 32),
                                                    (65, 173, 73)]), 12)
        elif kind == 'tint':
            paper = near(random.choice([(216, 234, 210), (233, 237, 153), (199, 226, 221), (252, 232, 241), (222, 231, 202)]), 8)
        elif kind == 'colour':
            ink = near(random.choice([(238, 33, 38), (230, 80, 150), (0, 110, 180), (0, 130, 110)]), 12)
        elif kind == 'headline':  # colours of 6 newspaper headlines and of textbook titles
            if not thick:
                layers = [l.filter(ImageFilter.MinFilter(5 if h > 100 and random.random() < 0.4 else 3)) for l in layers]
            ink = near(random.choice([(1, 173, 237), (46, 171, 224), (63, 77, 158), (224, 45, 50), (0, 138, 71)]), 12)
        elif kind == 'black':
            ink = near((0, 0, 0), 4)
        quality = (92, 96)
    else:
        k = random.uniform(0.6, 1.0) if look == 'bw-scan' else random.uniform(0.45, 0.8)  # scanned at 130-300 DPI
        layers = [l.resize((max(1, round(w * k)), max(1, round(h * k))), Image.BOX) for l in layers]
        blur = ImageFilter.GaussianBlur(random.uniform(0.3, 0.7))
        layers = [l.filter(blur) for l in layers]
        if look == 'bw-scan':
            if stamp is not None and random.random() < 0.4:  # a real black-and-white scan: the stamp is black too
                layers = [ImageChops.darker(*layers)]
            a = np.asarray(layers[0], dtype=np.float32)
            a = a + np.random.normal(0, 14, a.shape)
            layers[0] = Image.fromarray(np.where(a < random.uniform(100, 165), 0, 255).astype(np.uint8))
            ink = near((3, 3, 3), 3) if random.random() < 0.75 else near((35, 33, 33), 8)
        else:
            ink = near((random.randint(20, 95),) * 3, 4)
            if random.random() < 0.15:
                paper = near((240, 242, 252), 3)
        quality = (90, 96) if look == 'bw-scan' else (70, 92)
    if len(layers) == 2 and not disc and random.random() < 0.45:  # gold letterhead
        ink = near((130, 115, 55), 8) + random.randint(-35, 15)
    a, *over = [1 - np.asarray(l, dtype=np.float32)[..., None] / 255 for l in layers]
    out = paper * (1 - a) + ink * a
    if over:
        if disc:  # blue, gold and green are the colours of 3 textbooks
            color = near(random.choice([(0, 109, 168), (218, 171, 55), (0, 138, 71), (0, 109, 168), (218, 171, 55), (0, 138, 71),
                                        (215, 40, 45), (240, 130, 35), (120, 60, 145), (35, 31, 32)]), 15)
        else:
            green = random.randint(55, 140)
            color = np.array([random.randint(225, 255), green, min(170, green + random.randint(-5, 35))], dtype=np.float32)
        out *= 1 - over[0] * (1 - color / 255)
    if look == 'soft-scan':
        out += np.random.normal(0, random.uniform(0, 2.5), a.shape)
    img = _jpeg(Image.fromarray(out.clip(0, 255).astype(np.uint8)), *quality)
    return img if img.size == (w, h) else img.resize((w, h), Image.BICUBIC)


def apply_realworld_augmentations(img, preset_name, stamp=None, text=''):
    """Paper texture, uneven lighting, coloured ink, JPEG, scan noise, then skew."""
    p = _AUGMENTATION_PRESETS[preset_name]
    if p.get('looks'):
        return add_page_look(img, p['looks'], stamp, p.get('white_share', 0.03), p.get('loose_share', 0.0),
                             min_steps=p.get('steps_per_char', 0) * _steps_needed(text),
                             disc=stamp is not None and any(c in CIRCLED for c in text),
                             italic_share=p.get('italic_share', 0.0), headline_share=p.get('headline_share', 0.0),
                             thick_share=p.get('thick_share', 0.0))

    # 2. Real-world augmentations
    if p.get('paper_texture_prob', 0) > 0 and random.random() < p['paper_texture_prob']:
        img = add_real_paper_texture(
            img,
            bg_mean=p.get('bg_mean', 252.8),
            bg_std=p.get('bg_std', 6.4),
        )

    if p.get('uneven_illumination_prob', 0) > 0 and random.random() < p['uneven_illumination_prob']:
        img = add_uneven_illumination(img)

    if p.get('colored_ink_prob', 0) > 0 and random.random() < p['colored_ink_prob']:
        color = random.choice(['red', 'dark-red', 'blue'])
        img = add_colored_ink(img, color=color)

    if p.get('jpeg_quality_range') is not None and random.random() < 0.5:
        img = add_jpeg_artifacts(img, quality_range=p['jpeg_quality_range'])

    # 3. Calibrated scan noise (applied after JPEG to simulate real sensor+compression stack)
    if p.get('noise_intensity', 0) > 0:
        img = add_scan_noise_profile(img, noise_sigma=p['noise_intensity'] * 255 * 0.5,
                                     noise_prob=p['noise_prob'] * 0.5)

    # 4. Rotation (done last to keep background fill correct)
    max_rot = p.get('rotation_max_angle', 1.5)
    if max_rot > 0 and p.get('augment_prob', 0) > 0 and random.random() < p['augment_prob']:
        img = random_rotation(img, max_angle=max_rot)

    if p.get('tight_crop'):
        img = crop_to_ink(img)
    return img


def _dots_as_one_sign(text):
    """Write three or more dots in a row as one …

    A recognizer needs two steps (16 px) for each dot, because equal characters need a blank between them. Real dots
    are only 5-11 px apart at 48 px high, so it cannot count them.
    """
    return re.sub(r'\.{3,}|…\.*', '…', text)


def _draw_dots(text):
    """Text to draw for a label with …: mostly three dots, sometimes a long row as in a form to fill in."""
    most = 40 if len(text) < 50 else 15
    return re.sub('…', lambda m: '.' * (3 if random.random() < 0.6 else round(math.exp(random.uniform(math.log(4), math.log(most))))), text)


def widen_spaces(text):
    """Text to draw with wider spaces; the label keeps single spaces.

    Two cases from real laws: one gap that somebody left open ("71  /ສພຊ"), and a justified line.
    """
    words = text.split(' ')
    if len(words) < 2:
        return text
    if random.random() < 0.5:
        return '  '.join(words)
    gaps = [' '] * (len(words) - 1)
    gaps[random.randrange(len(gaps))] = ' ' * random.randint(2, 3)
    return words[0] + ''.join(g + w for g, w in zip(gaps, words[1:]))


def _ink_over(img, mask, color):
    """Print ink of this colour over the image where mask (0.0-1.0) is set; black text stays black."""
    a = np.asarray(img.convert('RGB'), dtype=np.float32)
    keep = 1 - mask[..., None] * (1 - np.array(color, dtype=np.float32) / 255)
    return Image.fromarray((a * keep).clip(0, 255).astype(np.uint8))


def _stamp_color():
    # Measured on the stamps of 4 real laws: about (243, 90, 115)
    return random.randint(225, 255), random.randint(70, 125), random.randint(95, 150)


def add_office_marks(img):
    """Add what a signature area leaves on a line crop, in colour. The label does not change.

    Half of the images get the edge of a round red stamp, 1 in 4 a pen stroke, and 1 in 4 becomes a red, thick
    name as stamped under a signature. Sizes and colours are measured on 4 real laws, relative to the line height:
    stamp 7.5 lines wide, ring 0.08 thick, covering 0.11-0.23 of the crop from below.
    """
    w, h = img.size
    kind = random.choices(['stamp', 'pen', 'red'], [2, 1, 1])[0]
    if kind == 'red':
        gray = img.convert('L')
        if h >= 50:
            gray = gray.filter(ImageFilter.MinFilter(3))
        ink = 1 - np.asarray(gray, dtype=np.float32) / max(1.0, _background_level(gray))
        return _ink_over(Image.new('RGB', img.size, 'white'), ink.clip(0, 1), _stamp_color())

    k = 3  # draw larger, then shrink, for smooth edges
    layer = Image.new('L', (w * k, h * k), 0)
    draw = ImageDraw.Draw(layer)
    depth = random.uniform(0.05, 0.35) * h  # how far the mark reaches into the crop
    x = random.uniform(0, w)
    if kind == 'stamp':
        r = random.uniform(2.8, 4.5) * h
        edge = random.choices(['bottom', 'top', 'left', 'right'], [7, 1, 1, 1])[0]
        cx, cy = {'bottom': (x, h - depth + r), 'top': (x, depth - r),
                  'left': (depth - r, random.uniform(0, h)), 'right': (w - depth + r, random.uniform(0, h))}[edge]
        line = random.uniform(0.05, 0.1) * h
        for radius, width in ((r, line), (r - 2.2 * line, 0.6 * line)):
            draw.ellipse([(cx - radius) * k, (cy - radius) * k, (cx + radius) * k, (cy + radius) * k],
                         outline=255, width=max(1, round(width * k)))
        color = _stamp_color()
    else:
        width = max(1, round(random.uniform(0.06, 0.12) * h * k))
        points = []
        for i in range(random.randint(2, 5)):  # tall up and down strokes; only the tops reach into the crop
            points += [(x, h * random.uniform(1.6, 2.2)), (x + random.uniform(0.3, 0.6) * h, h - depth * random.uniform(-0.3, 1))]
            x += random.uniform(0.5, 1.0) * h
        t = np.linspace(0, len(points) - 1, 12 * len(points))
        ease = (1 - np.cos(np.pi * (t % 1))) / 2
        p, i = np.array(points + points[-1:]), t.astype(int)
        curve = p[i] + (p[i + 1] - p[i]) * np.stack([t % 1, ease], axis=1)
        draw.line([tuple(q) for q in curve * k], fill=255, width=width, joint='curve')
        color = random.choice([(105, 100, 180), (60, 70, 170), (40, 40, 45)])  # blue pens and a black one
    mask = np.asarray(layer.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255
    if kind == 'stamp':  # stamp ink is uneven, with small holes
        spots = Image.fromarray(np.random.randint(0, 256, (h // 3 + 1, w // 3 + 1), dtype=np.uint8))
        mask = mask * (np.asarray(spots.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255 * 2.4 - 0.2).clip(0, 1)
    return _ink_over(img, mask, color)


# ============================================================================
#  GPU-Accelerated Augmentation Pipeline (PyTorch)
# ============================================================================

def _gpu_available():
    """Check if PyTorch CUDA is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def gpu_augment_batch(pil_images, device, noise_prob=0.3, blur_prob=0.3, augment_prob=0.5,
                      noise_intensity=0.04, blur_radius=0.9,
                      brightness_max=20.0, contrast_max=0.2, morph_prob=0.15):
    """
    Apply augmentations to a batch of PIL images using GPU tensors.
    Text rendering stays on CPU; only the pixel-level transforms run on GPU.
    Returns a list of augmented PIL images.
    """
    import torch
    import torch.nn.functional as F

    B = len(pil_images)
    if B == 0:
        return []

    # Find max dimensions for padding into a uniform batch
    max_h = max(img.size[1] for img in pil_images)
    max_w = max(img.size[0] for img in pil_images)
    orig_sizes = [(img.size[0], img.size[1]) for img in pil_images]  # (w, h)

    # Convert PIL → tensor batch [B, 1, H, W] on GPU (initialize with 255.0 WHITE so padding matches background)
    batch = torch.full((B, 1, max_h, max_w), 255.0, device=device, dtype=torch.float32)
    for i, img in enumerate(pil_images):
        arr = np.array(img, dtype=np.float32)
        h, w = arr.shape
        batch[i, 0, :h, :w] = torch.from_numpy(arr)

    # --- GPU Augmentations ---

    # 1. Brightness & Contrast
    if augment_prob > 0:
        mask = torch.rand(B, device=device) < augment_prob
        if mask.any():
            contrast = (1.0 - contrast_max) + (contrast_max * 2.0) * torch.rand(B, 1, 1, 1, device=device)
            brightness = -brightness_max + (brightness_max * 2.0) * torch.rand(B, 1, 1, 1, device=device)
            adjusted = (batch - 127.5) * contrast + 127.5 + brightness
            batch = torch.where(mask.view(B, 1, 1, 1), adjusted, batch)

    # 2. Gaussian noise
    if noise_prob > 0:
        mask = torch.rand(B, device=device) < noise_prob
        if mask.any():
            # Vary intensity around target
            intensity = noise_intensity * (0.5 + torch.rand(1, device=device).item())
            noise = torch.randn_like(batch) * intensity * 255
            noisy = batch + noise
            batch = torch.where(mask.view(B, 1, 1, 1), noisy, batch)

    # 3. Salt-and-pepper noise (reduced rate and 0.1% speckle so diacritics stay intact)
    if noise_prob > 0:
        mask = torch.rand(B, device=device) < (noise_prob * 0.15)
        if mask.any():
            sp = torch.rand_like(batch)
            salt = (sp > 0.999).float() * 255
            pepper = (sp < 0.001).float() * (-255)
            sp_noise = batch + salt + pepper
            batch = torch.where(mask.view(B, 1, 1, 1), sp_noise, batch)

    # 4. Background texture (paper grain)
    if augment_prob > 0:
        mask = torch.rand(B, device=device) < (augment_prob * 0.5)
        if mask.any():
            texture = torch.randn_like(batch) * 5
            batch = torch.where(mask.view(B, 1, 1, 1), batch + texture, batch)

    # 5. Gaussian blur (3x3 kernel, applied per-image via depthwise conv)
    if blur_prob > 0:
        mask = torch.rand(B, device=device) < blur_prob
        if mask.any():
            # Simple 3x3 Gaussian kernel
            kernel = torch.tensor([[1, 2, 1],
                                   [2, 4, 2],
                                   [1, 2, 1]], dtype=torch.float32, device=device)
            kernel = kernel / kernel.sum()
            kernel = kernel.view(1, 1, 3, 3)
            padded = F.pad(batch, (1, 1, 1, 1), mode='reflect')
            blurred = F.conv2d(padded, kernel, groups=1)
            batch = torch.where(mask.view(B, 1, 1, 1), blurred, batch)

    # 6. Erosion (simulate ink thickness / bleed)
    if augment_prob > 0 and morph_prob > 0:
        mask_erode = torch.rand(B, device=device) < (augment_prob * morph_prob)
        if mask_erode.any():
            padded = F.pad(batch, (1, 1, 1, 1), mode='reflect')
            eroded = -F.max_pool2d(-padded, kernel_size=3, stride=1, padding=0)
            batch = torch.where(mask_erode.view(B, 1, 1, 1), eroded, batch)

    # Clamp to valid range
    batch = batch.clamp(0, 255)

    # Convert back to PIL
    batch_np = batch.cpu().numpy().astype(np.uint8)
    results = []
    for i in range(B):
        ow, oh = orig_sizes[i]
        arr = batch_np[i, 0, :oh, :ow]
        results.append(Image.fromarray(arr, mode='L'))

    return results


# ============================================================================
#  .lstmf Writer
# ============================================================================

def write_uint32(f, v):
    f.write(struct.pack('<I', v))

def write_int32(f, v):
    f.write(struct.pack('<i', v))

def write_int16(f, v):
    f.write(struct.pack('<h', v))

def write_uint8(f, v):
    f.write(struct.pack('<B', v))

def write_int8(f, v):
    f.write(struct.pack('<b', v))

def write_string(f, s):
    data = s.encode('utf-8')
    write_uint32(f, len(data))
    f.write(data)

def write_char_vector(f, data):
    write_uint32(f, len(data))
    f.write(data)


def image_to_lstmf(img, text, filename, render_text=None, page_num=0):
    """Convert a PIL image + text to .lstmf binary format.

    Args:
        img:         PIL image (rendered WITHOUT spaces for Lao).
        text:        Original GT text (WITH spaces) — used as transcription.
        render_text: Space-stripped text used for rendering (WITH spaces removed).
                     If None, falls back to text. Box count must match rendered chars.
    """
    buf = io.BytesIO()

    # Save image as PNG bytes
    png_buf = io.BytesIO()
    img.save(png_buf, format='PNG')
    png_bytes = png_buf.getvalue()

    # Use render_text (no spaces) for pixel-box alignment since the image
    # was rendered without spaces. Use original text as transcription label.
    box_source = render_text if render_text is not None else text

    # Build boxes (one box per character spanning the whole image)
    w, h = img.size
    char_w = max(1, w // max(len(box_source), 1))
    boxes = []
    box_texts = []
    for i, ch in enumerate(box_source):
        x1 = i * char_w
        x2 = min((i + 1) * char_w, w)
        boxes.append((x1, 0, x2, h))
        box_texts.append(ch)

    # Serialize as TFile/ImageData
    # num_pages = 1
    write_uint32(buf, 1)
    # non_null flag
    write_uint8(buf, 1)
    # imagefilename
    write_string(buf, filename)
    # page_number
    write_int32(buf, page_num)
    # image_data (PNG bytes as char vector)
    write_char_vector(buf, png_bytes)
    # language
    write_string(buf, '')
    # transcription
    write_string(buf, text)
    # boxes (vector of TBOX: left, bottom, right, top as int16)
    write_uint32(buf, len(boxes))
    for (x1, y1, x2, y2) in boxes:
        write_int16(buf, x1)
        write_int16(buf, y1)
        write_int16(buf, x2)
        write_int16(buf, y2)
    # box_texts
    write_uint32(buf, len(box_texts))
    for bt in box_texts:
        write_string(buf, bt)
    # vertical
    write_int8(buf, 0)

    return buf.getvalue()


# ============================================================================
#  Sample generation (shared by the CPU and GPU paths)
# ============================================================================

_CFG = {}


def _init_worker(cfg):
    """Pool initializer: share the generation config (corpus, fonts, params)."""
    global _CFG
    _CFG = cfg


def _seed_sample(idx):
    """Seed each sample from (seed, idx): reproducible, and different in every
    worker process (forked workers would otherwise repeat the same choices)."""
    s = _CFG['seed'] * 1_000_003 + idx
    random.seed(s)
    np.random.seed(s % (2 ** 32))


def _is_bold(path):
    return 'bold' in os.path.basename(path).lower()


def _dark_on_light(img):
    """False for white letters on a colour, where stamps and pens would hide the text."""
    return _background_level(img.convert('L')) - int(np.asarray(img.convert('L')).min()) > 60


def _render_sample(text):
    """Render text with a random font and size.

    If a font can't render the text faithfully, other fonts are tried, then other
    corpus lines. Returns (image, layer with a stamp or colour discs or None, text the image shows), or (None, None, text).
    """
    cfg = _CFG
    # Decided once per image; no random draw when the option is off, so old seeds give the same images.
    own_digits = (cfg['lao_font_digits'] > 0 and re.search('[0-9]', text) is not None
                  and random.random() < cfg['lao_font_digits'])
    fonts, sec_fonts = cfg['digit_font_paths'] if own_digits else cfg['font_paths'], cfg['sec_font_paths']
    look = _AUGMENTATION_PRESETS[cfg['preset']] if cfg['preset'] else {}
    if 'bold_share' in look:  # digits and Latin get the weight of the Lao letters
        bold = random.random() < look['bold_share']
        same = lambda paths: [f for f in paths if _is_bold(f) == bold] or paths
        fonts, sec_fonts = same(fonts), same(sec_fonts)
    stamped = 'stamped_share' in look and STAMPED_FIELD.match(text) and random.random() < look['stamped_share']
    gap = random.uniform(0.03, 0.14) if look.get('letter_space_prob') and random.random() < look['letter_space_prob'] else 0.0
    dot_rows = look.get('dot_rows', False)
    for attempt in range(30):
        if attempt and attempt % 10 == 0:
            text = random.choice(cfg['lines'])
        if dot_rows:
            text = _dots_as_one_sign(text)
        shown = _draw_dots(text) if dot_rows else text
        sec = random.choice(sec_fonts) if sec_fonts else None
        if stamped and attempt < 10:
            drawn = render_stamped(text, random.choice(fonts), random.choice(cfg['font_sizes']), sec,
                                   cfg['sec_font_paths'], [f for f in cfg['font_paths'] if _is_bold(f)] or cfg['font_paths'],
                                   look.get('wide_stamp_share', 0.0), look.get('date_form_share', 0.0),
                                   look.get('month_stamp_share', 0.0))
            if drawn:
                return drawn
            continue
        if any(c in CIRCLED for c in text):
            letters = 'circled_letter_share' in look and random.random() < look['circled_letter_share']
            drawn = render_circled(shown, random.choice(fonts), random.choice(cfg['font_sizes']), sec, own_digits, gap,
                                   colour='looks' in look and not letters, letters=letters)
            if drawn and drawn[0]:
                return *drawn, text.translate(CIRCLES_TO_LETTERS) if letters else text
            continue
        wide = cfg['wide_spaces'] > 0 and random.random() < cfg['wide_spaces']
        img = render_line(widen_spaces(shown) if wide else shown, random.choice(fonts), random.choice(cfg['font_sizes']),
                          sec_font_path=sec, lao_font_digits=own_digits, letter_space=gap)
        if img is not None:
            return img, None, text
    return None, None, text


def _save_sample(img, text, name):
    cfg = _CFG
    out, ext = cfg['output_dir'], cfg['ext']
    img_path = os.path.join(out, f"{name}.{ext}")
    if ext == 'tif':
        img.save(img_path, format='TIFF', compression='tiff_lzw')
    elif ext == 'jpg':
        img.convert('RGB').save(img_path, format='JPEG', quality=95)
    else:
        img.save(img_path, format='PNG')
    with open(os.path.join(out, f"{name}.gt.txt"), 'w', encoding='utf-8') as f:
        f.write(text)
    if cfg['to_lstmf']:
        with open(os.path.join(out, f"{name}.lstmf"), 'wb') as f:
            f.write(image_to_lstmf(img, text, name))


def generate_sample(task):
    """Generate and save one sample (CPU path). Returns its name, or None if skipped."""
    idx, text = task
    _seed_sample(idx)
    img, stamp, text = _render_sample(text)
    if img is None:
        return None
    if _CFG['preset']:
        img = apply_preset_augmentation(img, _CFG['preset'], stamp, text)
    else:
        img = augment_image(img, **_CFG['aug'])
    if _CFG['office_marks'] > 0 and random.random() < _CFG['office_marks'] and stamp is None and _dark_on_light(img):
        img = add_office_marks(img)
    if _too_narrow(img, text, _CFG['preset']):
        return None
    name = f"{_CFG['prefix']}_{idx:07d}"
    _save_sample(img, text, name)
    return name


def generate_batch_gpu(tasks, device):
    """Render on CPU, augment pixels on GPU, then geometric and real-world ops on CPU.

    Returns the number of samples saved.
    """
    cfg = _CFG
    imgs, stamps, texts, names = [], [], [], []
    for idx, text in tasks:
        _seed_sample(idx)
        img, stamp, text = _render_sample(text)
        if img is not None:
            imgs.append(img)
            stamps.append(stamp)
            texts.append(text)
            names.append(f"{cfg['prefix']}_{idx:07d}")

    aug = cfg['aug']
    if aug['noise_prob'] > 0 or aug['blur_prob'] > 0 or aug['augment_prob'] > 0:
        imgs = gpu_augment_batch(imgs, device, **aug)

    p_aug = aug['augment_prob']
    for i in range(len(imgs)):
        # Presets rotate once at the end of apply_realworld_augmentations()
        if not cfg['preset'] and p_aug > 0 and random.random() < p_aug:
            imgs[i] = random_rotation(imgs[i], max_angle=1.5)
        if p_aug > 0 and random.random() < p_aug * 0.5:
            imgs[i] = random_perspective(imgs[i], distortion=0.03)
        if p_aug > 0 and random.random() < p_aug * 0.5:
            imgs[i] = random_scale(imgs[i], scale_range=(0.93, 1.07))
        if cfg['preset']:
            imgs[i] = apply_realworld_augmentations(imgs[i], cfg['preset'], stamps[i], texts[i])
        if cfg['office_marks'] > 0 and random.random() < cfg['office_marks'] and stamps[i] is None and _dark_on_light(imgs[i]):
            imgs[i] = add_office_marks(imgs[i])

    keep = [s for s in zip(imgs, texts, names) if not _too_narrow(s[0], s[1], cfg['preset'])]
    for img, text, name in keep:
        _save_sample(img, text, name)
    return len(keep)


# ============================================================================
#  Conversion: existing .tif + .gt.txt → .lstmf
# ============================================================================

def convert_to_lstmf(output_dir, ext='tif'):
    """Convert all existing .{ext} + .gt.txt pairs to .lstmf files."""
    import glob
    img_files = sorted(glob.glob(os.path.join(output_dir, f'*.{ext}')))
    converted = 0
    for img_path in img_files:
        base = os.path.splitext(img_path)[0]
        gt_path = base + '.gt.txt'
        lstmf_path = base + '.lstmf'

        if not os.path.exists(gt_path):
            continue
        if os.path.exists(lstmf_path):
            continue

        try:
            img = Image.open(img_path).convert('L')
            with open(gt_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
            if not text:
                continue

            lstmf_data = image_to_lstmf(img, text, os.path.basename(base))
            with open(lstmf_path, 'wb') as f:
                f.write(lstmf_data)
            converted += 1
        except Exception as e:
            print(f"  Warning: {img_path}: {e}")

    print(f"  ✓ Converted {converted} files to .lstmf")


# ============================================================================
#  Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Synthetic OCR Training Data Generator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic generation
    python3 gen_data_from_text.py --corpus text.txt --font font.ttf --count 10000

    # With heavy augmentation
    python3 gen_data_from_text.py --corpus text.txt --font font.ttf --count 50000 \\
        --noise 0.4 --blur 0.3 --augment 0.6 --to_lstmf

    # Convert existing image+.gt.txt to .lstmf
    python3 gen_data_from_text.py --convert_only --ext png --output_dir data/my-ground-truth
""")

    parser.add_argument('--corpus', help='Text file with one line per sample')
    parser.add_argument('--output_dir', required=True, help='Output directory for generated files')
    parser.add_argument('--font', nargs='+', default=[], help='Primary Lao font file(s) (.ttf/.otf)')
    parser.add_argument('--sec_font', nargs='+', default=[],
                        help='Secondary font file(s) for numbers/symbols (.ttf/.otf). Defaults to TimesNewRoman.ttf if available.')
    parser.add_argument('--lao_font_digits', type=float, default=0.0,
                        help='Share (0.0-1.0) of the lines with 0-9 whose digits and punctuation are drawn '
                             'with the Lao font instead of --sec_font (default: 0.0)')
    parser.add_argument('--wide_spaces', type=float, default=0.0,
                        help='Share (0.0-1.0) of the lines drawn with wider spaces, as in "71  /ສພຊ" and in '
                             'justified text; the label keeps single spaces (default: 0.0)')
    parser.add_argument('--office_marks', type=float, default=0.0,
                        help='Share (0.0-1.0) of the images with the edge of a red stamp, a pen stroke, or red '
                             'stamp letters, in colour; the label does not change (default: 0.0)')
    parser.add_argument('--count', type=int, default=1000, help='Number of samples to generate')
    parser.add_argument('--prefix', default='synth', help='Filename prefix (default: synth)')
    parser.add_argument('--no_repeat', action='store_true',
                        help='Use each corpus line at most once (default: pick lines at random, repeats allowed)')

    # Augmentation preset (Phase 2: real-world calibrated)
    parser.add_argument('--preset', default=None,
                        choices=list(_AUGMENTATION_PRESETS.keys()),
                        help=('Augmentation preset. Overrides --noise/--blur/--augment and '
                              'enables real-world augmentations (JPEG artifacts, paper texture, '
                              'uneven illumination, colored ink). '
                              'Choices: clean | scan-mild | scan-heavy | real-match | doc-scan | real-pages | real-pages-v2 | real-pages-v3 | real-pages-v4 | real-pages-v5. '
                              'real-match is calibrated from Phase 1 analysis of 50 real '
                              'Lao document lines (noise_σ=11.75, contrast=0.773).'))

    # Manual augmentation (used when --preset is not specified)
    parser.add_argument('--noise', type=float, default=0.0,
                        help='Noise probability 0.0-1.0 (default: 0.0)')
    parser.add_argument('--blur', type=float, default=0.0,
                        help='Blur probability 0.0-1.0 (default: 0.0)')
    parser.add_argument('--augment', type=float, default=0.0,
                        help='General augmentation probability 0.0-1.0 (rotation, scale, '
                             'perspective, erosion, contrast, texture)')
    parser.add_argument('--noise_intensity', type=float, default=0.04,
                        help='Amount/intensity of noise if applied e.g. 0.05 for 5%% (default: 0.04)')
    parser.add_argument('--blur_radius', type=float, default=0.9,
                        help='Radius/amount of blur if applied (default: 0.9)')
    parser.add_argument('--brightness_max', type=float, default=20.0,
                        help='Max random brightness shift if applied, e.g. 50 (default: 20.0)')
    parser.add_argument('--contrast_max', type=float, default=0.2,
                        help='Max random contrast shift if applied, e.g. 0.5 (default: 0.2)')
    parser.add_argument('--morph_prob', type=float, default=0.15,
                        help='Probability multiplier for morphology erosion/dilation (default: 0.15). Set to 0 to disable.')

    # Font rendering
    parser.add_argument('--font_size_min', type=int, help='Min font size (default: 28; real-pages, -v2 to -v5: 42)')
    parser.add_argument('--font_size_max', type=int, help='Max font size (default: 48; real-pages, -v2 to -v5: 64)')
    parser.add_argument('--max_line_chars', type=int, default=200, help='Max chars per line')

    # Output format
    parser.add_argument('--to_lstmf', action='store_true', help='Also generate .lstmf files')
    parser.add_argument('--ext', default='tif', choices=['tif', 'png', 'jpg'], help='Image output format (default: tif)')
    parser.add_argument('--convert_only', action='store_true',
                        help='Only convert existing images+.gt.txt to .lstmf (no generation)')

    # Performance
    parser.add_argument('--workers', type=int, default=4, help='Parallel CPU workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'],
                        help='Device for augmentation: cpu (multiprocessing) or cuda (GPU batched)')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for GPU mode (default: 128)')

    args = parser.parse_args()

    # Convert-only mode
    if args.convert_only:
        print(f"  Converting .{args.ext}+.gt.txt → .lstmf in {args.output_dir}")
        convert_to_lstmf(args.output_dir, args.ext)
        return

    # Validate
    for name in ('lao_font_digits', 'wide_spaces', 'office_marks'):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f'--{name} must be between 0 and 1')
    if not args.corpus:
        print("Error: --corpus required for generation mode")
        sys.exit(1)

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load corpus
    lines = load_corpus(args.corpus, max_line_chars=args.max_line_chars)
    if not lines:
        print(f"Error: No valid lines in {args.corpus}")
        sys.exit(1)
    print(f"  Corpus: {len(lines)} lines from {args.corpus}")

    # Font sizes
    lo, hi = _AUGMENTATION_PRESETS[args.preset].get('font_size', (28, 48)) if args.preset else (28, 48)
    args.font_size_min = args.font_size_min or lo
    args.font_size_max = args.font_size_max or hi
    font_sizes = list(range(args.font_size_min, args.font_size_max + 1, 2))
    if not font_sizes:
        font_sizes = [36]

    # Font paths (validate they exist)
    font_paths = [f for f in args.font if os.path.exists(f)]
    for f in args.font:
        if not os.path.exists(f):
            print(f"  Warning: font not found: {f}")
    if not font_paths:
        # Fall back to system fonts that actually contain Lao glyphs
        import glob
        sys_fonts = sorted(glob.glob('/usr/share/fonts/**/*.ttf', recursive=True) +
                           glob.glob('/Library/Fonts/**/*.ttf', recursive=True))
        font_paths = [f for f in sys_fonts if _font_cmap(f) and font_covers(f, 'ກາ')][:3]
        if not font_paths:
            print("Error: no Lao font found. Pass one with --font (e.g. fonts/saysettha_ot.ttf).")
            sys.exit(1)
        print(f"  No --font specified, using system Lao fonts: {font_paths}")

    # If font_paths contains both Lao/primary fonts and Times/Roman/Latin-only fonts (e.g. from --font fonts/*),
    # separate them so primary font_paths only has Lao fonts and sec_font_paths gets the Latin/Roman fonts.
    if len(font_paths) > 1:
        lao_candidates = [f for f in font_paths if not any(k in os.path.basename(f).lower() for k in ['times', 'roman', 'serif', 'arial', 'liberation', 'courier'])]
        if lao_candidates and len(lao_candidates) < len(font_paths):
            if not args.sec_font:
                args.sec_font = [f for f in font_paths if f not in lao_candidates]
            font_paths = lao_candidates

    print(f"  Primary Fonts: {len(font_paths)} font(s), sizes {args.font_size_min}-{args.font_size_max}")

    # Secondary font paths for numbers/symbols (Times New Roman fallback)
    sec_font_paths = [f for f in args.sec_font if os.path.exists(f)]
    if not sec_font_paths:
        import glob
        script_dir = os.path.dirname(os.path.abspath(__file__))
        default_tnr = [
            os.path.join(script_dir, 'laoocr_core/font/TimesNewRoman.ttf'),
            'laoocr_core/font/TimesNewRoman.ttf',
            '/System/Library/Fonts/Supplemental/Times New Roman.ttf',
            '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf'
        ]
        sec_font_paths = [f for f in default_tnr if os.path.exists(f)]
        if not sec_font_paths:
            sec_font_paths = font_paths
    print(f"  Secondary Fonts: {len(sec_font_paths)} font(s) for numbers/symbols")

    digit_font_paths = [f for f in font_paths if font_has_own_digits(f)] if args.lao_font_digits else []
    if args.lao_font_digits:
        skipped = [os.path.basename(f) for f in font_paths if f not in digit_font_paths]
        print(f"  Lao-font digits: {args.lao_font_digits:.0%} of the lines with 0-9, {len(digit_font_paths)} font(s)"
              + (f"; not used, no usable 0-9: {', '.join(skipped)}" if skipped else ""))
        if not digit_font_paths:
            print("Error: --lao_font_digits needs a Lao font with its own 0-9.")
            sys.exit(1)

    # How each primary font will be rendered
    for fp in font_paths:
        mode = ('HarfBuzz shaping' if font_shapes_correctly(fp)
                else 'cluster fallback renderer (HarfBuzz unavailable or broken for this font)')
        print(f"    {os.path.basename(fp)}: {mode}")
    if _font_cmap(font_paths[0]) is None:
        print("  Note: install fonttools (pip install fonttools) to skip glyphs a font lacks")

    # Drop corpus lines containing characters no font can draw: their images
    # would show boxes or gaps while the label still names the character.
    all_fonts = font_paths + [f for f in sec_font_paths if f not in font_paths]
    drawable = lambda ch: ch.isspace() or ch in CIRCLED or any(font_covers(f, ch) for f in all_fonts)
    bad_chars = {ch for line in set(lines) for ch in line if not drawable(ch)}
    if bad_chars:
        before = len(lines)
        lines = [l for l in lines if not any(ch in bad_chars for ch in l)]
        print(f"  Dropped {before - len(lines)} corpus lines with characters no font can draw: "
              f"{' '.join(sorted(bad_chars))[:120]}")
        if not lines:
            print("Error: no renderable lines left in the corpus.")
            sys.exit(1)

    print(f"  Count: {args.count}")
    if args.preset:
        pdesc = _AUGMENTATION_PRESETS[args.preset]['_description']
        print(f"  Preset: {args.preset} — {pdesc}")
    else:
        print(f"  Noise: {args.noise:.0%} (intensity: {args.noise_intensity})  Blur: {args.blur:.0%} (radius: {args.blur_radius})")
        print(f"  Augment: {args.augment:.0%} (bright_max: {args.brightness_max}, cont_max: {args.contrast_max}, morph_prob: {args.morph_prob:.2f})")
    print(f"  Output: {args.output_dir}")
    print(f"  Format: .{args.ext} + .gt.txt" + (" + .lstmf" if args.to_lstmf else ""))

    use_gpu = (args.device == 'cuda')
    if use_gpu:
        if not _gpu_available():
            print("  ⚠ CUDA not available, falling back to CPU")
            use_gpu = False
        else:
            import torch
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  Device: GPU ({gpu_name})  batch_size={args.batch_size}")
    else:
        print(f"  Device: CPU  workers={args.workers}")
    print()

    # Resolve preset vs. manual augmentation params
    if args.preset:
        aug = preset_base_params(args.preset)
    else:
        aug = dict(noise_prob=args.noise, blur_prob=args.blur, augment_prob=args.augment,
                   noise_intensity=args.noise_intensity, blur_radius=args.blur_radius,
                   brightness_max=args.brightness_max, contrast_max=args.contrast_max,
                   morph_prob=args.morph_prob)

    cfg = dict(lines=lines, font_paths=font_paths, sec_font_paths=sec_font_paths,
               lao_font_digits=args.lao_font_digits, digit_font_paths=digit_font_paths,
               wide_spaces=args.wide_spaces, office_marks=args.office_marks,
               font_sizes=font_sizes, output_dir=args.output_dir, ext=args.ext,
               to_lstmf=args.to_lstmf, prefix=args.prefix, seed=args.seed,
               preset=args.preset, aug=aug)
    if args.no_repeat:
        if args.count > len(lines):
            print(f"  Note: only {len(lines)} lines, so {len(lines)} samples instead of {args.count}")
        tasks = list(enumerate(random.sample(lines, min(args.count, len(lines)))))
    else:
        tasks = [(i, random.choice(lines)) for i in range(args.count)]

    t0 = time.time()
    done = 0

    def report(n):
        if n and n % 1000 == 0:
            sps = n / (time.time() - t0)
            print(f"  [{n:7d}/{args.count}] {sps:.0f} samples/sec  ETA: {(args.count - n) / max(sps, 1):.0f}s")

    if use_gpu:
        import torch
        device = torch.device('cuda')
        _init_worker(cfg)
        bs = args.batch_size
        for start in range(0, len(tasks), bs):
            done += generate_batch_gpu(tasks[start:start + bs], device)
            if done % 1000 < bs:
                report(done - done % 1000)
    else:
        workers = max(1, min(args.workers, args.count))
        if workers > 1:
            with multiprocessing.Pool(workers, initializer=_init_worker, initargs=(cfg,)) as pool:
                for name in pool.imap_unordered(generate_sample, tasks, chunksize=50):
                    if name:
                        done += 1
                        report(done)
        else:
            _init_worker(cfg)
            for task in tasks:
                if generate_sample(task):
                    done += 1
                    report(done)

    elapsed = time.time() - t0
    print(f"\n  ✓ Generated {done} samples in {elapsed:.1f}s ({done/max(elapsed,0.01):.0f}/sec)")
    if done < args.count:
        print(f"  ⚠ Skipped {args.count - done} samples that no font could render faithfully or that were too narrow to read")
    print(f"  Output: {args.output_dir}")

    # Count files
    n_img = len([f for f in os.listdir(args.output_dir) if f.endswith(f'.{args.ext}')])
    n_gt = len([f for f in os.listdir(args.output_dir) if f.endswith('.gt.txt')])
    n_lstmf = len([f for f in os.listdir(args.output_dir) if f.endswith('.lstmf')])
    print(f"  Files: {n_img} .{args.ext}, {n_gt} .gt.txt" +
          (f", {n_lstmf} .lstmf" if args.to_lstmf else ""))


if __name__ == '__main__':
    main()
