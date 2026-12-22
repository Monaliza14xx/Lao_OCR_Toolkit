#!/usr/bin/env python3
"""Human-in-the-loop labelling: correct a model's draft for each real line image.

    python3 experiments/review_lines.py page data/real-lines     # writes review.html
    (open it, correct each line, press Enter to accept, then "Download")
    python3 experiments/review_lines.py apply data/real-lines ~/Downloads/corrections.json

The draft is <name>.pred.txt (your model) if it exists, else <name>.ocr.txt
(Tesseract, written by segment_document.py). When both exist, lines where they
disagree most come first. Accepted lines are saved as <name>.gt.txt; lines that
already have one are not shown again. Everything stays on your computer.
"""

import base64
import difflib
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen_data_from_text import normalize_lao_text  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>Review lines</title>
<style>body{font:16px sans-serif;margin:2em auto;max-width:900px}img{max-width:100%;max-height:70px;border:1px solid #ccc}
.row{margin:1.2em 0;padding:.6em;border-left:6px solid #ddd}.ok{border-color:#2a2}.skip{border-color:#c33;opacity:.5}
textarea{width:100%;font-size:22px}header{position:sticky;top:0;background:#fff;padding:.5em 0}</style>
<header><b id="n"></b> accepted. Enter = accept and go on, Esc = skip (unreadable or bad crop).
<button onclick="save()">Download</button></header>
__ROWS__
<script>
const key='review:'+location.pathname, done=JSON.parse(localStorage.getItem(key)||'{}'), rows=[...document.querySelectorAll('.row')];
function show(r){const d=done[r.dataset.name];r.className='row'+(d===undefined?'':d===null?' skip':' ok');
  document.getElementById('n').textContent=Object.values(done).filter(v=>v!==null).length+' / '+rows.length}
function set(r,v){done[r.dataset.name]=v;localStorage.setItem(key,JSON.stringify(done));show(r)}
rows.forEach((r,i)=>{const t=r.querySelector('textarea');if(done[r.dataset.name])t.value=done[r.dataset.name];show(r);
  t.onkeydown=e=>{if(e.key!=='Enter'&&e.key!=='Escape')return;e.preventDefault();set(r,e.key==='Enter'?t.value:null);
    rows[i+1]&&rows[i+1].querySelector('textarea').focus()};
  t.oninput=()=>{delete done[r.dataset.name];show(r)}});
function save(){const ok=Object.fromEntries(Object.entries(done).filter(([,v])=>v!==null));
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(ok,null,1)]));
  a.download='corrections.json';a.click()}
</script>"""


def images(folder):
    return {str(p.relative_to(folder)): p for p in sorted(folder.rglob("*"))
            if p.suffix.lower() in (".png", ".jpg", ".tif") and not p.stem.endswith("_layout")}


def read(path):
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def page(folder):
    rows = []
    for name, img in images(folder).items():
        ocr, pred = read(img.with_suffix(".ocr.txt")), read(img.with_suffix(".pred.txt"))
        draft = pred if pred is not None else ocr
        if draft is None or img.with_suffix(".gt.txt").exists():
            continue
        agree = difflib.SequenceMatcher(None, ocr, pred).ratio() if ocr and pred else 0
        data = base64.b64encode(img.read_bytes()).decode()
        kind = "jpeg" if img.suffix.lower() == ".jpg" else img.suffix.lower()[1:]
        rows.append((agree, f'<div class="row" data-name="{html.escape(name)}"><small>{html.escape(name)}</small><br>'
                            f'<img src="data:image/{kind};base64,{data}"><textarea rows="1">{html.escape(draft)}</textarea></div>'))
    rows.sort(key=lambda r: r[0])  # least agreement first
    (folder / "review.html").write_text(PAGE.replace("__ROWS__", "".join(r for _, r in rows)), encoding="utf-8")
    print(f"{len(rows)} lines to review: {folder / 'review.html'}")


def apply(folder, corrections):
    known, n = images(folder), 0
    for name, text in json.loads(Path(corrections).read_text(encoding="utf-8")).items():
        text = normalize_lao_text(text)
        if name in known and text:  # only images that are really in this folder
            known[name].with_suffix(".gt.txt").write_text(text + "\n", encoding="utf-8")
            n += 1
    print(f"saved {n} .gt.txt files in {folder}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "page":
        page(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "apply":
        apply(Path(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(__doc__)
