# Evaluation Metrics in the Lao OCR Toolkit

How every number in the training log, TensorBoard and `torch_train.py compare` is computed.
The code is in `laoocr_core/metrics.py` (metrics), `laoocr_core/lao_classes.py` (character classes,
clusters), `laoocr_core/training.py` (what is logged) and `laoocr_core/compare.py` (test tables).

| Metric | Unit | Normalised | Look-alike pairs | Where |
|---|---|---|---|---|
| [CER](#1-cer-lenient-character-error-rate) | character | yes | cost 0.5 | training log, compare |
| [Strict CER](#2-strict-cer) | character | no | cost 1 | training log |
| [CluER](#3-cluer-cluster-error-rate) | cluster | no | cost 1 | training log |
| [WER](#4-wer-word-error-rate) | space-separated word | no | cost 1 | training log, compare |
| [CoER](#5-coer-component-error-rate) | character, per class | yes | counted as 1 error | training log (eval), compare |
| [ACC](#6-acc-line-accuracy) | line | no | – | training log |
| [compare "Accuracy"](#7-accuracy-in-the-compare-test-tables) | combined score | – | – | compare test tables |

## 0. Decoding, normalisation and alignment

**Decoding.** Every line is decoded with greedy CTC: the most likely class at each frame, repeats
merged, blanks dropped. Only the frames that belong to the line are decoded, so padding added for
wider lines in the batch does not change a prediction (`--padding legacy` decodes the whole padded
width, as before the padding fix). The training log always decodes greedily; the `compare` test
tables can use CTC beam search instead (`--beam_width`, optionally with `--lm_corpus`).

**Normalisation** (`normalize_lao_text`), used by CER and CoER only:

- Unicode NFC
- ໍ + າ → ຳ (a tone mark between them is moved in front): the two spellings look identical
- zero-width characters (U+200B, U+200C, U+200D, U+FEFF) removed
- `ll` → `II`, `lX` / `1X` → `IX` (Roman numerals)
- Thai vowels เ แ โ ใ ไ → Lao ເ ແ ໂ ໃ ໄ (visually identical)
- leading/trailing spaces and trailing `,` `.` removed

**Alignment.** Prediction and ground truth are aligned with Levenshtein edit distance. Each position
is a match, a **substitution (S)** (wrong character), a **deletion (D)** (a ground-truth character
is missing) or an **insertion (I)** (an extra character in the prediction).

## 1. CER: lenient character error rate

$$CER = \frac{S + D + I}{N}$$

$N$ = number of characters in the ground truth.

- Both strings are normalised first (§0).
- A substitution inside a visually similar pair costs **0.5** instead of 1:
  ໃ/ໄ, ດ/ຕ, ນ/ມ, ບ/ປ, ກ/ຖ, ຜ/ຝ, ພ/ຟ (`LAO_SIMILAR_PAIRS`).
- **Training log:** pooled over lines, total edit cost ÷ total ground-truth characters.
- **compare test tables:** the **mean of per-line CERs**, so a short line weighs as much as a long
  one. The two are not directly comparable.

This is the CER used for early stopping (`--target_error_rate`), the `_best.pt` checkpoint and the
learning-rate scheduler.

## 2. Strict CER

Same formula as CER, on the raw strings: no normalisation, every edit costs 1. Pooled over lines.
Logged as `train_cer_strict` / `eval_cer_strict` and in TensorBoard as `Eval/CER_strict`.
Strict CER is never below lenient CER on the same lines, apart from the small effect of
normalisation on the length $N$.

## 3. CluER: cluster error rate

$$CluER = \frac{S_{cl} + D_{cl} + I_{cl}}{N_{cl}}$$

The same edit distance, but over **clusters**: a base character together with the marks stacked on
it (classes `tone`, `upper_vowel`, `lower_vowel`, `special`, plus any other Unicode combining mark).
A mark with no base is its own unit.

```
ກິ່ນເຂົ້າ  →  ກິ່ | ນ | ເ | ຂົ້ | າ      (5 clusters, 9 characters)
```

A missed tone mark costs 1 of about 15 characters in CER but 1 of about 8 clusters in CluER, so
errors in the stacked tiers are not hidden by the many easy baseline characters. Any error inside
a cluster makes the whole cluster wrong. Raw strings, pooled over lines. Logged as `train_cluer` /
`eval_cluer`, TensorBoard `Eval/CluER`.

## 4. WER: word error rate

$$WER = \frac{S_w + D_w + I_w}{N_w}$$

The edit distance over the pieces between spaces, each wrong piece costing 1. Written Lao does not
put spaces between words, so a "word" here is usually a phrase. Pooled over lines, in training and
in compare.

## 5. CoER: component error rate

CoER shows **which kind of character** the errors fall on, to diagnose the vertical stacks of Lao
script. For a class $c$:

$$CoER_c = \frac{S_c + D_c + I_c}{N_c}$$

- Substitutions and deletions are counted for the class of the **ground-truth** character;
  insertions for the class of the **predicted** character (it does not exist in the ground truth).
- $N_c$ = number of class-$c$ characters in the ground truth.
- Strings are normalised (§0). A substitution inside a look-alike pair still counts as one whole
  error here.
- Insertions add to the numerator but not to $N_c$, so **CoER can exceed 100%** for a class the
  model often inserts.
- A class with no characters in the ground truth ($N_c = 0$) has no CoER; it is left out.
- Pooled over lines. In the training log CoER comes from the eval split; between eval runs the
  README's `CoER*` comes from the training batch only.

The Tesseract-side scripts (`tesseract_tools.py`, `experiments/compare_cross.py`) count only
substitutions and deletions ($I_c$ is not added), so their CoER is never above 100% and is not
directly comparable with the numbers above.

**Character classes** follow the 5 tiers Lao stacks in (`laoocr_core/lao_classes.py`, used by every
script):

| Tier | Class | Characters |
|------|-------|-----------|
| 1 | `tone` | ່ ້ ໊ ໋ |
| 2 | `upper_vowel` | ັ ິ ີ ຶ ື ົ ໍ, ໌ (cancellation mark) |
| 3 | `consonant` | the 27 consonants (ກ–ຮ) plus ໜ ໝ and ຽ |
| 3 | `before_vowel` | ເ ແ ໂ ໃ ໄ |
| 3 | `rear_vowel` | ະ າ ຳ |
| 4 | `special` | ຼ (subscript ລ) |
| 5 | `lower_vowel` | ຸ ູ |
| – | `lao_number` / `digit` | ໐–໙ / 0–9 |
| – | `latin` | A–Z a–z |
| – | `space` | the space character |
| – | `symbol` | punctuation and signs, incl. ໆ and ຯ |
| – | `other` | anything else, including the Pali / Sanskrit / Khmu letters and marks (ຆ ຉ ຌ ຎ–ຓ ຘ ຠ ຨ ຩ ຬ ໞ ໟ ຺ ໎), which modern official Lao doesn't use |

## 6. ACC: line accuracy

$$ACC = \frac{\text{lines predicted exactly}}{\text{all lines}}$$

A line counts only if the prediction equals the ground truth character for character (raw strings,
no normalisation). Logged as `train_acc` / `eval_acc`, TensorBoard `Train/Accuracy`, `Eval/Accuracy`.

## 7. "Accuracy" in the compare test tables

In the test-set tables of `torch_train.py compare` (synthetic and real-world folders), the column
**Accuracy is not line accuracy**. It is a combined score:

$$Accuracy = \max\left(0,\ 1 - \frac{\overline{CER} + WER + \overline{CoER}}{3}\right)$$

- $\overline{CER}$ = mean of per-line lenient CERs (§1).
- $\overline{CoER}$ = plain average of $CoER_c$ over **every class present**, including `space`,
  `symbol` and `other`, so a rare class moves it as much as `consonant` does.

Models in those tables are ranked by this score. For a precise comparison, read CER, WER and the
CoER columns rather than this single number.

**Example.** A test folder with two lines; the model drops one tone mark (້) on line 1:

| | Ground truth | Prediction | Characters | Errors | Line CER |
|---|---|---|---|---|---|
| Line 1 | ນັ້ນແມ່ນຫຍັງ | ນັນແມ່ນຫຍັງ | 12 | 1 (deletion of ້) | 1 / 12 = 8.33% |
| Line 2 | ສະບາຍດີ ທຸກຄົນ | ສະບາຍດີ ທຸກຄົນ | 14 | 0 | 0% |

1. $\overline{CER}$ = (8.33% + 0%) / 2 = **4.17%**
2. WER: line 1 is one word and it is wrong; line 2 has two words, both right.
   WER = 1 / 3 = **33.33%**
3. CoER per class present in the ground truth (pooled over both lines):

   | Class | $N_c$ | Errors | $CoER_c$ |
   |---|---|---|---|
   | tone | 2 | 1 | 50% |
   | upper_vowel | 4 | 0 | 0% |
   | lower_vowel | 1 | 0 | 0% |
   | consonant | 15 | 0 | 0% |
   | before_vowel | 1 | 0 | 0% |
   | rear_vowel | 2 | 0 | 0% |
   | space | 1 | 0 | 0% |

   $\overline{CoER}$ = 50% / 7 classes = **7.14%**
4. Accuracy = 1 − (4.17% + 33.33% + 7.14%) / 3 = 1 − 14.88% = **85.12%**

For the same two lines, line accuracy (ACC, §6) is 1 / 2 = 50%, strict CER is 1 / 26 = 3.85% and
CluER is 1 / 19 = 5.26%. Note how one missing tone mark is diluted: 50% tone CoER becomes 7.14%
after averaging with six error-free classes, and WER (one phrase-long "word" wrong) dominates the
score.

## 8. Where each number comes from

| Where | Lines scored | Metrics |
|---|---|---|
| Training log, every `--debug_interval` steps (`train_*`) | the **current training batch** only | CER, strict CER, CluER, WER, ACC |
| Training log, every 5 × `--debug_interval` steps (`eval_*`) | eval split (`list.val`), **at most 50 batches** | CER, strict CER, CluER, WER, ACC, CoER, eval loss |
| `compare`, Train / Eval tables | read from each model's `training.log` (row with the lowest eval CER) | CER, WER, ACC as logged |
| `compare`, test tables (`--custom_img_dir`, `--custom_realworld_img_dir`) | every image + `.gt.txt` pair in the folder | per-line mean CER, WER, CoER, combined Accuracy (§7) |

Notes:

- Early stopping compares `--target_error_rate` with the eval CER when an evaluation ran at that
  step, and with the training-batch CER otherwise.
- With a batch size of 64 the eval split is capped at 3,200 lines (50 batches).
- When reporting results, say which CER you use (lenient or strict, pooled or per-line mean) and use
  the same one for every model in a table.
