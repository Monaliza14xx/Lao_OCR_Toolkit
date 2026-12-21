#!/usr/bin/env bash
# Nested training sets of 50,000 / 100,000 / 200,000 images, one validation set and the test sets.
#   bash experiments/make_dataset_sizes.sh                           # full size
#   DIV=1000 OUT=/tmp/trial bash experiments/make_dataset_sizes.sh   # quick trial
#   PY=python3 bash experiments/make_dataset_sizes.sh                # e.g. on Colab
#
# 50k = part1 (50k), 100k = part1+2 (100k), 200k = part1+2+3 (200k).
# Every image has its own line: part1 uses lines 1-50,000 of train_200k.txt, part2 the next 50,000,
# part3 the next 100,000. Needs data/corpus_lao_eng/ (run experiments/make_size_texts.py) and data/fonts/.
# LAW_CROPS=<dir of .jpg + .gt.txt> adds the real law lines: dev_law (4 laws) and test_law (9 laws).
# PARTS="part1 val" generates only those; PARTS=none only rewrites the file lists.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
OUT=${OUT:-data}
DIV=${DIV:-1}
WORKERS=${WORKERS:-8}
SETS=$OUT/lao-eng
TEXT=data/corpus_lao_eng
PARTS=${PARTS:-part1 part2 part3 val test_synth test_unseen test_old_style}
want() { [[ " $PARTS " == *" $1 "* ]]; }
mkdir -p "$SETS"

gen() {  # dir text first_line count font_group seed preset
  [ "$4" -gt 0 ] || return 0  # nothing to make (tiny trial)
  local tmp="$SETS/.lines_$1_$5_$7.txt"
  sed -n "$3,$(($3 + $4 - 1))p" "$TEXT/$2.txt" >"$tmp"
  "$PY" gen_data_from_text.py --corpus "$tmp" --output_dir "$SETS/$1" \
    --prefix "$5-$7" --font data/fonts/"$5"/* --sec_font data/fonts/latin/* \
    --count "$4" --seed "$6" --preset "$7" --ext png --to_lstmf --workers "$WORKERS" --no_repeat
  rm -f "$tmp"
}

mix() {  # dir text first_line count seed : document fonts 60% clean office scan + 30% rough scan, 10% styled
  local n=$(($4 / DIV)) a b
  a=$((n * 6 / 10)); b=$((n * 3 / 10))
  gen "$1" "$2" "$3" "$a" train_document "$5" doc-scan
  gen "$1" "$2" $(($3 + a)) "$b" train_document $(($5 + 1)) real-match
  gen "$1" "$2" $(($3 + a + b)) $((n - a - b)) train_styles $(($5 + 2)) doc-scan
}

# Every call needs its own seed: the seed decides fonts and noise.
if want part1; then mix part1 train_200k 1 50000 101; fi
if want part2; then mix part2 train_200k $((50000 / DIV + 1)) 50000 201; fi
if want part3; then mix part3 train_200k $((100000 / DIV + 1)) 100000 301; fi
if want val; then mix val val_10k 1 10000 401; fi
if want test_synth; then mix test_synth test_novel 1 3000 501; fi
if want test_unseen; then gen test_unseen test_novel $((3000 / DIV + 1)) $((3000 / DIV)) test_unseen 601 doc-scan; fi
if want test_old_style; then gen test_old_style test_old_style 1 $((525 / DIV)) test_unseen 701 doc-scan; fi

if [ -n "${LAW_CROPS:-}" ]; then
  # laws 000-003 (rows 8-11) are the dev set that may be studied; the other 9 stay unseen
  mkdir -p "$SETS/dev_law" "$SETS/test_law"
  for f in "$LAW_CROPS"/*.jpg "$LAW_CROPS"/*.gt.txt; do
    case $(basename "$f") in law_00[0-3]_*) cp "$f" "$SETS/dev_law/" ;; *) cp "$f" "$SETS/test_law/" ;; esac
  done
  for d in dev_law test_law; do "$PY" gen_data_from_text.py --convert_only --ext jpg --output_dir "$SETS/$d"; done
fi

lists() {  # model_name part...
  local dir="$OUT/$1" part
  shift
  for part in "$@" val; do [ -d "$SETS/$part" ] || return 0; done  # skip sizes not generated yet
  mkdir -p "$dir"
  for part in "$@"; do find "$SETS/$part" -name '*.lstmf'; done | sort >"$dir/list.train"
  find "$SETS/val" -name '*.lstmf' | sort >"$dir/list.val"
  echo "$dir: $(wc -l <"$dir/list.train") train, $(wc -l <"$dir/list.val") val"
}

lists lao_eng_50k part1
lists lao_eng_100k part1 part2
lists lao_eng_200k part1 part2 part3
