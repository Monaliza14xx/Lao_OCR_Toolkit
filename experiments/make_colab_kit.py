#!/usr/bin/env python3
"""Pack what Google Colab needs to generate the Lao+English line dataset (50k / 100k / 200k images).

    python3 experiments/make_size_texts.py            # once: the training and eval texts
    python3 experiments/make_colab_kit.py [law_crops_dir]

Writes data/colab/lao_dataset_kit.zip and data/colab/lao_dataset_colab.ipynb.
Upload both to Google Drive, folder "lao-ocr", and open the notebook in Colab.
Run again after the corpus, fonts, generator or real labels change.
"""

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "colab"


def kit_files(law_crops):
    """(path on disk, path in the zip)"""
    for name in ("gen_data_from_text.py", "experiments/make_dataset_sizes.sh",
                 "data/corpus_lao_eng/train_50k.txt", "data/corpus_lao_eng/train_100k.txt",
                 "data/corpus_lao_eng/train_200k.txt", "data/corpus_lao_eng/val_10k.txt",
                 "data/corpus_lao_eng/test_novel.txt", "data/corpus_lao_eng/test_old_style.txt",
                 "data/fonts/fonts.csv"):
        yield ROOT / name, name
    for group in ("train_document", "train_styles", "test_unseen", "latin"):
        for font in sorted((ROOT / "data/fonts" / group).iterdir()):
            if font.suffix.lower() in (".ttf", ".otf"):
                yield font, f"data/fonts/{group}/{font.name}"
    if law_crops:
        for p in sorted(law_crops.iterdir()):
            if p.name.endswith((".jpg", ".gt.txt")):
                yield p, f"law_crops/{p.name}"
    # real labelled lines; folder names become doc00, doc01... (Lao names can break unzip)
    folders = sorted({p.parent for p in (ROOT / "data/real-lines").rglob("*.gt.txt")})
    for i, folder in enumerate(folders):
        for gt in sorted(folder.glob("*.gt.txt")):
            stem = gt.name[:-len(".gt.txt")]
            img = folder / f"{stem}.png"
            if img.exists():
                yield img, f"real_lines/doc{i:02d}_{stem}.png"
                yield gt, f"real_lines/doc{i:02d}_{stem}.gt.txt"


SETUP = '''
from google.colab import drive
drive.mount('/content/drive')
'''

CONFIG = '''
import os, shutil, subprocess, sys, tarfile, time, zipfile
from pathlib import Path

DRIVE = Path('/content/drive/MyDrive/lao-ocr')   # where you uploaded the zip
ROOT = Path('/content/lao')                      # code, text, fonts
DATA = Path('/content/data')                     # generated images (fast local disk)
DIV = 1                                          # 1 = full size

with zipfile.ZipFile(DRIVE / 'lao_dataset_kit.zip') as z:
    z.extractall(ROOT)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'fonttools'], check=True)

from PIL import features
assert features.check('raqm'), 'Run !apt-get install -y libraqm0 then Runtime > Restart session'

def make(parts, out, div, crops=False):
    env = dict(os.environ, PY=sys.executable, OUT=str(out), DIV=str(div),
               PARTS=parts, WORKERS=str(os.cpu_count()))
    if crops and (ROOT / 'law_crops').exists():
        env['LAW_CROPS'] = str(ROOT / 'law_crops')
    subprocess.run(['bash', 'experiments/make_dataset_sizes.sh'], cwd=ROOT, env=env, check=True)

print('ready:', os.cpu_count(), 'CPU,', shutil.disk_usage('/content').free // 10**9, 'GB free')
'''

TRIAL = '''
# Quick trial (about 600 images). Look at the pictures before the long run.
trial = Path('/content/trial'); shutil.rmtree(trial, ignore_errors=True)
t = time.time()
make('part1 val test_synth test_unseen', trial, 500 if DIV == 1 else DIV)
n = len(list(trial.rglob('*.lstmf')))
print(f'{n} samples in {time.time() - t:.0f} s')

import matplotlib.pyplot as plt
from PIL import Image
for p in sorted(trial.rglob('*.png'))[::max(1, n // 8)][:8]:
    plt.figure(figsize=(14, 1)); plt.imshow(Image.open(p), cmap='gray'); plt.axis('off'); plt.show()
'''

GENERATE = '''
# part1 = the 50k set. Later add 'part2' (50k more = the 100k set), then 'part3' (100k more = the 200k set),
# and run again: parts already saved on Drive are skipped, also after Colab disconnects.
WANTED = ['val', 'test_synth', 'test_unseen', 'test_old_style', 'part1']

for part in WANTED:
    saved = DRIVE / f'{part}.tar'
    if saved.exists():
        print(part, 'already on Drive'); continue
    folder = DATA / 'lao-eng' / part
    shutil.rmtree(folder, ignore_errors=True)
    make(part, DATA, DIV)
    if not folder.exists():
        print(part, 'has no images at this size'); continue
    keep_all = part.startswith('test')            # training only reads the .lstmf files
    local = Path(f'/content/{part}.tar')
    with tarfile.open(local, 'w') as tar:
        for f in sorted(folder.iterdir()):
            if keep_all or f.suffix == '.lstmf':
                tar.add(f, arcname=f'{part}/{f.name}')
    shutil.copy(local, saved.with_suffix('.tmp')); saved.with_suffix('.tmp').rename(saved)
    local.unlink(); shutil.rmtree(folder)
    print(part, 'saved to Drive')
'''

REAL = '''
# Real lines: your labelled letter, and the law lines (dev_law = may study, test_law = never train).
real = DATA / 'lao-eng' / 'real_lines'
shutil.copytree(ROOT / 'real_lines', real, dirs_exist_ok=True)
subprocess.run([sys.executable, 'gen_data_from_text.py', '--convert_only', '--ext', 'png',
                '--output_dir', str(real)], cwd=ROOT, check=True)
make('none', DATA, DIV, crops=True)
for name in ('real_lines', 'dev_law', 'test_law'):
    folder = DATA / 'lao-eng' / name
    if folder.exists():
        with tarfile.open(DRIVE / f'{name}.tar', 'w') as tar:
            tar.add(folder, arcname=name)
        print(name, len(list(folder.glob('*.lstmf'))), 'samples saved to Drive')
'''

UNPACK = '''
# Run this before training (after cells 1 and 2): unpack from Drive and write the file lists.
for saved in sorted(DRIVE.glob('*.tar')):
    with tarfile.open(saved) as tar:
        tar.extractall(DATA / 'lao-eng')
make('none', DATA, DIV)
'''


def notebook():
    md = ("# Lao + English OCR line dataset\n"
          "Upload `lao_dataset_kit.zip` to Google Drive in a folder named `lao-ocr`, then run the cells in order. "
          "A CPU runtime is enough.\n\n"
          "| set | training images | parts | space on Drive |\n|---|---:|---|---:|\n"
          "| 50k | 50,000 | part1 | about 1.4 GB |\n| 100k | 100,000 | part1 + part2 | about 2.8 GB |\n"
          "| 200k | 200,000 | part1 + part2 + part3 | about 5.6 GB |\n\n"
          "Every image has its own text line. The 100k set contains the 50k set, and the 200k set contains the 100k set.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": md}]
    cells += [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
               "source": src.strip("\n")} for src in (SETUP, CONFIG, TRIAL, GENERATE, REAL, UNPACK)]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}}}


def main():
    law_crops = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if law_crops and not law_crops.is_dir():
        sys.exit(f"Not a folder: {law_crops}")
    OUT.mkdir(parents=True, exist_ok=True)
    files = list(kit_files(law_crops))
    with zipfile.ZipFile(OUT / "lao_dataset_kit.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path, name in files:
            z.write(path, name)
    nb = notebook()
    for cell in nb["cells"][1:]:
        compile(cell["source"], "cell", "exec")
    (OUT / "lao_dataset_colab.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    size = (OUT / "lao_dataset_kit.zip").stat().st_size / 1e6
    real = sum(n.startswith("real_lines/") for _, n in files) // 2
    law = sum(n.startswith("law_crops/") for _, n in files) // 2
    print(f"{OUT}: {len(files)} files, {size:.0f} MB, {real} real lines, {law} law lines")


if __name__ == "__main__":
    main()
