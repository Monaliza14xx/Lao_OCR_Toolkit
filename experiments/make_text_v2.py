#!/usr/bin/env python3
"""Second version of the 50k and 100k training texts: more of what the models read wrong, and more document types.

    python3 experiments/make_text_v2.py [--avoid FOLDER ...]

Writes data/corpus_lao_eng/train_50k_v2.txt and train_100k_v2.txt. The old files are not changed.
The 50k file is the first half of the 100k file. Each 50,000 lines are:

  33,000  lines of the old text (laws, news, English), without lines that have a broken label or are in the benchmark
   3,500  unused real lines with the numbers laws print: "ມາດຕາ 25", "1. ...", dates, numbers with 0
   1,500  unused real lines with many lower vowels (ຸ ູ)
   1,000  unused real lines with many , . ;
  10,000  made-up lines, 2,500 each: textbook, ID card, invoice, bill
   1,000  made-up lines with signs the old text never has: cm³ ກມ² CO₂ Al₂O₃ 4 × 8

Names, addresses, phone and ID numbers are random, not from real people. Except for the signs ² ³ ₂ ₃ ×,
only characters that the old text already has are used. No new line shares a 30-character piece with val,
test or the benchmark laws. --avoid does the same for the .gt.txt / .pred.txt labels in more folders, and
also takes out old lines that share such a piece.
"""

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from build_lao_eng_corpus import LAO_DIGITS, MONTHS  # noqa: E402
from gen_data_from_text import normalize_lao_text  # noqa: E402
from make_size_texts import CORPUS, LONG, pieces, read  # noqa: E402

HALF = 50_000
REAL = {"number": 3500, "lower vowel": 1500, "symbol": 1000}
DOCS = 2500      # lines of each document type
SCIENCE = 1000   # lines with ² ³ ₂ ₃ ×
NEW_SIGNS = set("²³₂₃×")
MAX_LEN = 100
SHORT_REPEAT = 8  # a short line such as "ໃບຮັບເງິນ" may appear this often in 50,000 lines

GIVEN = ("ສົມພອນ ບຸນມີ ຄຳພອນ ສົມສັກ ສີສຸກ ບຸນທັນ ຄຳຫຼ້າ ອານຸສອນ ພອນໄຊ ວຽງໄຊ ສຸກສະຫວັນ ທອງໄຊ ຈັນທະລາ ມະນີວັນ ດາວອນ "
         "ແສງດາວ ບົວວອນ ຄຳແພງ ສຸພາພອນ ລັດດາວັນ ວິໄລພອນ ບຸນຊູ ຄູນມີ ພູວຽງ ສຸດາ ນຸດຈະລີ ທິບພະວັນ ບຸນນຳ ຫຸມແພງ ຈຸລາພອນ").split()
SUR_A = "ພົມມະ ແກ້ວ ສີ ໄຊຍະ ຈັນທະ ສຸວັນນະ ອິນທະ ບຸນຍະ ພັນທະ ຫຼວງ ສຸລິຍະ ມະນີ ເພັດ ວິໄລ ທຳມະ".split()
SUR_B = "ວົງ ສັກ ວົງສາ ສຸກ ລາດ ພັນ ໄຊ ຈັກ ສົມບັດ ວັນ ສີ ພູມີ".split()
VILLAGES = ("ໂພນຕ້ອງ ທົ່ງປົ່ງ ໂພນສະອາດ ດົງໂດກ ຊ້າງຄູ້ ໜອງບົວ ໂພນໄຊ ດອນກອຍ ຫ້ວຍຫົງ ສີຖານເໜືອ ວັດນາກ ໂພນທັນ ໜອງແຕ່ງ "
            "ທ່າເດື່ອ ນາໄຊ ໂນນສະຫວ່າງ ດົງປ່າລານ ຫ້ວຍຊາຍ ໂພນຂາມ ທົ່ງນາ ດອນດູ່ ໜອງດ້ວງ ຊຸມຊົນ ບຸ່ງຂະຫຍອງ").split()
PLACES = {
    "ນະຄອນຫຼວງວຽງຈັນ": "ຈັນທະບູລີ ສີໂຄດຕະບອງ ໄຊເສດຖາ ສີສັດຕະນາກ ນາຊາຍທອງ ໄຊທານີ ຫາດຊາຍຟອງ ສັງທອງ ປາກງື່ມ",
    "ຫຼວງພະບາງ": "ຫຼວງພະບາງ ຊຽງເງິນ ນານ ປາກອູ ນ້ຳບາກ ງອຍ ປາກແຊງ ໂພນໄຊ ຈອມເພັດ ວຽງຄຳ ພູຄູນ",
    "ສະຫວັນນະເຂດ": "ອຸທຸມພອນ ອາດສະພັງທອງ ພີນ ເຊໂປນ ນອງ ສອງຄອນ ຈຳພອນ ຊົນນະບູລີ ໄຊບູລີ",
    "ຈຳປາສັກ": "ປາກເຊ ຊະນະສົມບູນ ບາຈຽງຈະເລີນສຸກ ປາກຊ່ອງ ປະທຸມພອນ ໂພນທອງ ຈຳປາສັກ ສຸຂຸມາ ມຸນລະປະໂມກ ໂຂງ",
    "ຄຳມ່ວນ": "ທ່າແຂກ ມະຫາໄຊ ໜອງບົກ ຫີນບູນ ຍົມມະລາດ ບົວລະພາ ນາກາຍ",
    "ວຽງຈັນ": "ໂພນໂຮງ ທຸລະຄົມ ແກ້ວອຸດົມ ກາສີ ວັງວຽງ ເຟືອງ",
    "ຊຽງຂວາງ": "ແປກ ຄຳ ໜອງແຮດ ຄູນ ພູກູດ ຜາໄຊ",
    "ບໍລິຄຳໄຊ": "ປາກຊັນ ທ່າພະບາດ ປາກກະດິງ ບໍລິຄັນ ຄຳເກີດ",
    "ອຸດົມໄຊ": "ໄຊ ຫຼາ ນາໝໍ້ ງາ ແບງ ຮຸນ ປາກແບງ",
    "ສາລະວັນ": "ສາລະວັນ ຕະໂອ້ຍ ຕຸ້ມລານ ລະຄອນເພັງ ວາປີ ຄົງເຊໂດນ ເລົ່າງາມ",
}
ETHNIC = "ລາວ ກຶມມຸ ມົ້ງ ຜູ້ໄທ ລື້ ໄຕ ກະຕາງ ມະກອງ ອາຄາ ຍວນ".split()
JOBS = "ນັກຮຽນ|ນັກສຶກສາ|ຊາວນາ|ຄູສອນ|ພະນັກງານລັດ|ຄ້າຂາຍ|ທຸລະກິດສ່ວນຕົວ|ແພດ|ກຳມະກອນ|ວິສະວະກອນ|ແມ່ບ້ານ|ຂັບລົດ".split("|")
GOODS = [tuple(x.split(":")) for x in (  # name:unit:price from:price to, in thousand kip
    "ເຈ້ຍ A4:ແພັກ:35:60|ບິກ:ກ້ານ:3:10|ປຶ້ມຂຽນ:ຫົວ:5:20|ສໍດຳ:ກ້ານ:2:6|ມຶກພິມ:ຕະຫຼັບ:250:950|ແຟ້ມເອກະສານ:ອັນ:10:35|"
    "ເຂົ້າສານ:ກິໂລ:12:25|ນ້ຳດື່ມ:ແພັກ:15:30|ໄຂ່ໄກ່:ແຜງ:45:75|ນ້ຳຕານ:ກິໂລ:15:25|ນ້ຳປາ:ຕຸກ:12:28|ນ້ຳມັນພືດ:ຕຸກ:30:55|"
    "ສະບູ:ກ້ອນ:7:18|ຢາຖູແຂ້ວ:ຫຼອດ:15:35|ຊີມັງ:ຖົງ:45:70|ດິນຈີ່:ກ້ອນ:1:3|ສາຍໄຟ:ແມັດ:5:18|ຫຼອດໄຟ LED:ໜ່ວຍ:20:85|"
    "ທໍ່ນ້ຳ PVC:ເສັ້ນ:25:120|ຄອມພິວເຕີ:ເຄື່ອງ:6500:18000|ເຄື່ອງພິມ:ເຄື່ອງ:2500:9000|ໂຕະ:ໜ່ວຍ:450:1800|ຕັ່ງ:ໜ່ວຍ:120:650|ຕູ້ເຢັນ:ໜ່ວຍ:2800:7500").split("|")]
FOODS = [tuple(x.split(":")) for x in (
    "ເຝີງົວ:ຖ້ວຍ:30:50|ເຂົ້າປຽກ:ຖ້ວຍ:25:40|ຕຳໝາກຫຸ່ງ:ຈານ:20:40|ປີ້ງໄກ່:ໂຕ:70:120|ລາບງົວ:ຈານ:45:80|ເຂົ້າຜັດ:ຈານ:30:55|ຊຸບໜໍ່ໄມ້:ຈານ:25:45|"
    "ແກງປາ:ຖ້ວຍ:40:75|ຂົ້ວຜັກບົ້ງ:ຈານ:25:45|ເຂົ້າໜຽວ:ຕິບ:10:15|ກາເຟເຢັນ:ຈອກ:18:35|ນ້ຳໝາກກ້ຽງ:ຈອກ:15:30|ນ້ຳດື່ມ:ຕຸກ:5:10|ເບຍ:ແກ້ວ:18:30|ນ້ຳກ້ອນ:ຖັງ:8:15").split("|")]
SUBJECTS = "ຄະນິດສາດ|ພາສາລາວ|ວິທະຍາສາດ|ປະຫວັດສາດ|ພູມສາດ|ຟີຊິກສາດ|ເຄມີສາດ|ຊີວະສາດ|ສຶກສາພົນລະເມືອງ|ພາສາອັງກິດ|ໂລກອ້ອມຕົວ".split("|")
TOPICS = ("ການບວກ ແລະ ການລົບ|ຕົວເລກ 0 ຫາ 100|ຮູບສາມແຈ|ຮູບສີ່ແຈ|ເລກສ່ວນຮ້ອຍ|ລະບົບສຸລິຍະ|ສັດ ແລະ ພືດ|ດິນ ນ້ຳ ແລະ ອາກາດ|ຮ່າງກາຍຂອງຄົນເຮົາ|"
          "ຊີວິດຢູ່ຊົນນະບົດ|ລະດູການໃນປະເທດລາວ|ປ່າໄມ້ ແລະ ສິ່ງແວດລ້ອມ|ແມ່ນ້ຳຂອງ|ອານາຈັກລ້ານຊ້າງ|ສຸຂະພາບ ແລະ ອະນາໄມ|ສຸພາສິດລາວ|ຄຳສັບ ແລະ ປະໂຫຍກ|"
          "ວັນນະຄະດີລາວ|ພະລັງງານ ແລະ ໄຟຟ້າ|ປະຊາກອນ ແລະ ການພັດທະນາ|ບຸນປີໃໝ່ລາວ|ການປູກຝັງ ແລະ ການລ້ຽງສັດ").split("|")

GASES = {"ອົກຊີແຊນ": "O₂", "ໄນໂຕຣເຈນ": "N₂", "ໄຮໂດຣເຈນ": "H₂", "ໂອໂຊນ": "O₃", "ກາກບອນໄດອອກໄຊ": "CO₂", "ນ້ຳ": "H₂O", "ຫີນປູນ": "CaCO₃", "ຊິລິກາ": "SiO₂"}
FORMULAS = "O₂ N₂ H₂ O₃ CO₂ H₂O CaCO₃ SiO₂ NO₂ SO₂ SO₃ NH₃ N₂O Al₂O₃ Fe₂O₃ HNO₃ H₂CO₃ Na₂CO₃ MgCl₂ CaCl₂ FeCl₃ NaNO₃".split()
REACTIONS = ("C + O₂ = CO₂|2H₂ + O₂ = 2H₂O|N₂ + 3H₂ = 2NH₃|S + O₂ = SO₂|2SO₂ + O₂ = 2SO₃|4Al + 3O₂ = 2Al₂O₃|CaCO₃ = CaO + CO₂|2NO + O₂ = 2NO₂|"
             "CO₂ + H₂O = H₂CO₃|Fe₂O₃ + 3CO = 2Fe + 3CO₂|2Fe + 3Cl₂ = 2FeCl₃|Mg + Cl₂ = MgCl₂").split("|")


class Maker:
    """Random made-up lines. Every method named after a document type returns one line."""

    def __init__(self, rng, words):
        self.r, self.words = rng, words

    def pick(self, seq): return self.r.choice(seq)
    def n(self, a, b): return self.r.randint(a, b)
    def digits(self, k): return "".join(self.pick("0123456789") for _ in range(k))
    def word(self): return self.pick(self.words)
    def person(self): return f"{self.pick(GIVEN)} {self.pick(SUR_A)}{self.pick(SUR_B)}"
    def titled(self): return f"{self.pick(['ທ່ານ', 'ທ້າວ', 'ນາງ'])} {self.person()}"
    def phone(self): return self.pick([f"020 {self.digits(4)} {self.digits(4)}", f"020 {self.digits(8)}", f"021 {self.digits(6)}", f"(856-20) {self.digits(8)}"])

    def date(self, a=1995, b=2026):
        d, m, y = self.n(1, 28), self.n(1, 12), self.n(a, b)
        return self.pick([f"{d:02d}/{m:02d}/{y}", f"{d}/{m}/{y}", f"{d:02d}-{m:02d}-{y}", f"{d:02d}.{m:02d}.{y}", f"{d} {MONTHS[m - 1]} {y}"])

    def money(self, thousands=None):
        v = thousands * 1000 if thousands else self.pick([self.n(1, 99) * 1000, self.n(1, 999) * 1000, self.n(1, 9999) * 1000, self.n(1, 99999) * 500])
        return f"{v:,}".replace(",", self.pick([".", ".", ","]))

    def place(self):
        prov = self.pick(list(PLACES))
        return self.pick(VILLAGES), self.pick(PLACES[prov].split()), prov

    def shop(self):
        return self.pick(["ບໍລິສັດ {} ຈຳກັດ", "ບໍລິສັດ {} ການຄ້າ ຈຳກັດ", "ຮ້ານ {}", "ຮ້ານອາຫານ {}", "ໂຮງພິມ {}", "ວິສາຫະກິດ {}"]).format(self.pick(SUR_A) + self.pick(SUR_B))

    def item(self, goods):
        name, unit, lo, hi = self.pick(goods)
        q, p = self.n(1, 40 if goods is GOODS else 6), self.n(int(lo), int(hi))
        sep = self.pick([".", ".", ","])
        f = lambda v: f"{v * 1000:,}".replace(",", sep)
        return name, unit, q, f(p), f(p * q)

    def id_card(self):
        v, d, p = self.place()
        return self.pick([
            lambda: f"ຊື່ ແລະ ນາມສະກຸນ: {self.person()}", lambda: f"ຊື່ ແລະ ນາມສະກຸນ {self.titled()}",
            lambda: f"ວັນ ເດືອນ ປີເກີດ: {self.date(1950, 2010)}", lambda: f"ວັນເດືອນປີເກີດ {self.date(1950, 2010)}",
            lambda: f"ເລກທີ {self.digits(2)}-{self.digits(8)}", lambda: f"ບັດປະຈຳຕົວເລກທີ: {self.digits(self.n(8, 12))}",
            lambda: f"ອອກໃຫ້ວັນທີ: {self.date(2010, 2026)}", lambda: f"ໝົດອາຍຸວັນທີ: {self.date(2025, 2036)}",
            lambda: f"ວັນທີອອກບັດ {self.date(2010, 2026)} ໝົດອາຍຸ {self.date(2025, 2036)}",
            lambda: f"ບ້ານ {v} ເມືອງ {d}", lambda: f"ບ້ານ {v}, ເມືອງ {d}, {'' if p.startswith('ນະຄອນ') else 'ແຂວງ '}{p}",
            lambda: f"ທີ່ຢູ່ປັດຈຸບັນ: ບ້ານ {v}, ໜ່ວຍ {self.n(1, 40):02d}, ເຮືອນເລກທີ {self.n(1, 600)}",
            lambda: f"ບ້ານເກີດ: {v} ເມືອງ: {d} ແຂວງ: {p}",
            lambda: f"ສັນຊາດ: ລາວ ຊົນເຜົ່າ: {self.pick(ETHNIC)} ສາສະໜາ: {self.pick(['ພຸດ', 'ຜີ', 'ຄຣິດ', '-'])}",
            lambda: f"ເພດ: {self.pick(['ຊາຍ', 'ຍິງ'])} ອາຍຸ: {self.n(15, 90)} ປີ", lambda: f"ອາຊີບ: {self.pick(JOBS)}",
            lambda: f"ລວງສູງ: {self.n(145, 188)} ຊມ ໝວດເລືອດ: {self.pick(['A', 'B', 'AB', 'O'])}",
            lambda: f"ປຶ້ມສຳມະໂນຄົວເລກທີ {self.n(1, 999):03d} ລົງວັນທີ {self.date(2000, 2025)}",
            lambda: f"ຊື່ພໍ່: {self.person()} ຊື່ແມ່: {self.person()}",
            lambda: self.pick(["ບັດປະຈຳຕົວ", "ບັດປະຈຳຕົວພົນລະເມືອງລາວ", "ລາຍເຊັນເຈົ້າຂອງບັດ", "IDENTITY CARD"]),
        ])()

    def invoice(self):
        name, unit, q, p, t = self.item(GOODS)
        v, d, prov = self.place()
        rate = self.pick([7, 10])
        return self.pick([
            lambda: f"{self.n(1, 30)} {name} {q} {unit} {p} {t}", lambda: f"{self.n(1, 30)}. {name} ຈຳນວນ {q} {unit} ລາຄາ {p} ກີບ",
            lambda: f"{name} {q} {unit} x {p} = {t} ກີບ", lambda: f"{name} {unit} {q} {p} {t}",
            lambda: f"ໃບແຈ້ງໜີ້ເລກທີ: {self.digits(3)}/{self.n(2018, 2026)}", lambda: f"Invoice No: INV-{self.n(2018, 2026)}-{self.digits(4)}",
            lambda: f"ໃບເກັບເງິນເລກທີ {self.digits(6)} ວັນທີ {self.date(2018, 2026)}", lambda: f"ວັນທີ: {self.date(2018, 2026)} ກຳນົດຊຳລະ: {self.date(2018, 2026)}",
            lambda: f"ລວມເປັນເງິນ {self.money()} ກີບ", lambda: f"ລວມທັງໝົດ: {self.money()} LAK", lambda: f"ມູນຄ່າລວມ {self.money()} ກີບ",
            lambda: f"ອາກອນມູນຄ່າເພີ່ມ {rate}%: {self.money()}", lambda: f"ອມພ {rate}% {self.money()} ກີບ", lambda: f"ສ່ວນຫຼຸດ {self.pick([3, 5, 10, 15, 20, 30, 50])}% = {self.money()} ກີບ",
            lambda: f"ເລກປະຈຳຕົວຜູ້ເສຍອາກອນ: {self.digits(12)}", lambda: f"ຊື່ລູກຄ້າ: {self.pick([self.titled, self.shop])()}",
            lambda: f"{self.shop()} ໂທ: {self.phone()}", lambda: f"ທີ່ຢູ່: ບ້ານ {v}, ເມືອງ {d}, {prov}",
            lambda: f"ເລກບັນຊີ: {self.digits(3)}-{self.digits(2)}-{self.digits(2)}-{self.digits(8)}-{self.digits(3)}",
            lambda: f"ມັດຈຳ {self.pick([20, 30, 50])}% ຈຳນວນ {self.money()} ກີບ, ຍັງເຫຼືອ {self.money()} ກີບ",
            lambda: f"ອັດຕາແລກປ່ຽນ 1 USD = {self.n(17, 23)}{self.pick(['.', ','])}{self.digits(3)} LAK",
            lambda: self.pick(["ໃບແຈ້ງໜີ້", "ໃບສະເໜີລາຄາ", "ລ/ດ ລາຍການ ຈຳນວນ ຫົວໜ່ວຍ ລາຄາ ເປັນເງິນ", "ຜູ້ຮັບເງິນ ຜູ້ຈ່າຍເງິນ", "INVOICE", "ຜູ້ອຳນວຍການ ພະແນກບັນຊີ"]),
        ])()

    def bill(self):
        name, unit, q, p, t = self.item(FOODS)
        old, use, rate, m = self.n(100, 98000), self.n(12, 900), self.n(350, 1900), f"{self.n(1, 12):02d}/{self.n(2018, 2026)}"
        return self.pick([
            lambda: f"{name} {q} {p} {t}", lambda: f"{q} {name} {t}", lambda: f"{name} x{q} {t} ກີບ", lambda: f"{name} {q} {unit} {t}",
            lambda: f"ໂຕະ {self.n(1, 40)} ເວລາ {self.n(6, 23):02d}:{self.n(0, 59):02d}", lambda: f"ໃບບິນເລກທີ {self.digits(5)} ວັນທີ {self.date(2018, 2026)}",
            lambda: f"ລວມ {self.money()} ກີບ", lambda: f"ຮັບເງິນ {self.money()} ເງິນທອນ {self.money()}", lambda: f"ເງິນສົດ: {self.money()}",
            lambda: f"ຄ່າໄຟຟ້າປະຈຳເດືອນ {m}", lambda: f"ຄ່ານ້ຳປະປາປະຈຳເດືອນ {m} ຈຳນວນ {self.n(3, 90)} ແມັດກ້ອນ",
            lambda: f"ເລກເດີມ {old} ເລກໃໝ່ {old + use} ຈຳນວນໃຊ້ {use} kWh", lambda: f"{use} kWh x {rate} = {f'{use * rate:,}'.replace(',', '.')} ກີບ",
            lambda: f"ລະຫັດຜູ້ໃຊ້ໄຟ: {self.digits(9)}", lambda: f"ໝາຍເລກກົງເຕີ: {self.digits(8)}", lambda: f"ກຳນົດຈ່າຍກ່ອນວັນທີ {self.date(2018, 2026)}",
            lambda: f"ໜີ້ຄ້າງຈ່າຍ {self.money()} ກີບ ຄ່າປັບໄໝ {self.money()} ກີບ", lambda: f"ຄ່າອິນເຕີເນັດ {self.pick([20, 30, 50, 100, 200])} Mbps {self.money()} ກີບ/ເດືອນ",
            lambda: f"ຄ່າໂທລະສັບ ເບີ {self.phone()}", lambda: f"ຊື່ຜູ້ໃຊ້: {self.titled()}", lambda: f"ຄ່າບໍລິການ {self.pick([5, 7, 10])}% {self.money()}",
            lambda: self.pick(["ໃບຮັບເງິນ", "ໃບບິນຄ່າໄຟຟ້າ", "ໃບບິນຄ່ານ້ຳປະປາ", "ຂອບໃຈທີ່ໃຊ້ບໍລິການ", "ກະລຸນາກວດເງິນກ່ອນອອກຈາກຮ້ານ", "RECEIPT", "TOTAL"]),
        ])()

    def textbook(self):
        w, a, b, c = self.word, self.n(2, 99), self.n(2, 99), self.n(2, 12)
        q, s = self.n(1, 20), self.pick(TOPICS)
        k, price = self.n(2, 9), self.n(2, 15) * 1000
        have = (k * price // 10000 + self.n(1, 5)) * 10000
        line = self.pick([
            lambda: f"ບົດທີ {q} {s}", lambda: f"ບົດຮຽນທີ {q}: {s}", lambda: f"{self.n(1, 9)}.{self.n(1, 9)} {s}", lambda: f"ວິຊາ {self.pick(SUBJECTS)} ຊັ້ນປະຖົມສຶກສາປີທີ {self.n(1, 5)}",
            lambda: f"ວິຊາ {self.pick(SUBJECTS)} ຊັ້ນມັດທະຍົມສຶກສາປີທີ {self.n(1, 7)}", lambda: f"ຮູບທີ {self.n(1, 9)}.{self.n(1, 30)} {s}", lambda: f"ຕາຕະລາງທີ {self.n(1, 9)}.{self.n(1, 12)}: {s}",
            lambda: f"ຄຳສັບ: {w()}, {w()}, {w()}, {w()}, {w()}", lambda: f"{q}. ຈົ່ງແຕ່ງປະໂຫຍກດ້ວຍຄຳວ່າ: {w()}, {w()}, {w()}.", lambda: f"{q}. ຈົ່ງອະທິບາຍຄວາມໝາຍຂອງຄຳວ່າ “{w()}”.",
            lambda: f"{q}) ຄຳວ່າ {w()} ແລະ {w()} ແຕກຕ່າງກັນຄືແນວໃດ?", lambda: f"ກ. {w()} ຂ. {w()} ຄ. {w()} ງ. {w()}", lambda: f"ກ) {w()}; ຂ) {w()}; ຄ) {w()}.",
            lambda: f"ຕົວຢ່າງ {q}: {a} + {b} = {a + b}", lambda: f"{a + b} - {b} = {a}; {a} x {c} = {a * c}", lambda: f"{q}) {a * c} : {c} = ...", lambda: f"{a} + {b} = ... {a + b} - {a} = ...",
            lambda: f"{self.pick(['ທ້າວ', 'ນາງ'])} {self.pick(GIVEN)} ມີເງິນ {have:,} ກີບ, ຊື້ປຶ້ມ {k} ຫົວ, ຫົວລະ {price:,} ກີບ.".replace(",0", ".0"),
            lambda: f"ເສັ້ນຮອບຂອງຮູບສີ່ແຈສາກ = ({a} + {b}) x 2 = {(a + b) * 2} ຊມ", lambda: f"ຈຸດປະສົງ: ນັກຮຽນສາມາດອະທິບາຍ ກ່ຽວກັບ {s}", lambda: f"ໜ້າ {self.n(1, 280)}",
            lambda: f"ອ່ານບົດເລື່ອງ “{s}” ແລ້ວຕອບຄຳຖາມຂໍ້ {self.n(1, 4)} ຫາ {self.n(5, 10)}.",
            lambda: self.pick(["ຄຳຖາມທ້າຍບົດ", "ຈົ່ງຕອບຄຳຖາມລຸ່ມນີ້:", "ບົດເຝິກຫັດ", "ກິດຈະກຳ", "ສະຫຼຸບບົດຮຽນ", "ຈົ່ງຕື່ມຄຳໃສ່ບ່ອນຫວ່າງ:", "ຈົ່ງເລືອກຄຳຕອບທີ່ຖືກຕ້ອງ:"]),
        ])()
        return line.translate(LAO_DIGITS) if self.r.random() < 0.15 and not re.search("[A-Za-z]", line) else line

    def science(self):
        a, b, c = self.n(2, 60), self.n(2, 60), self.n(2, 20)
        v = self.pick([f"{self.n(2, 999)}", f"{self.n(1, 99)},{self.n(1, 9)}", f"{self.n(1, 900)}.{self.digits(3)}"])
        sq, cu = self.pick(["ມ²", "ຊມ²", "ກມ²", "m²", "cm²", "km²"]), self.pick(["ມ³", "ຊມ³", "m³", "cm³"])
        gas, gas2 = self.r.sample(list(GASES), 2)
        f, g, h = self.r.sample(FORMULAS, 3)
        _, d, prov = self.place()
        area = [
            lambda: f"ເນື້ອທີ່ {v} {sq}", lambda: f"ເມືອງ {d} ມີເນື້ອທີ່ {v} {self.pick(['ກມ²', 'km²'])}", lambda: f"ຄວາມໜາແໜ້ນ {self.n(3, 900)} ຄົນ/{self.pick(['ກມ²', 'km²'])}",
            lambda: f"ຫ້ອງຮຽນກວ້າງ {a} m ຍາວ {b} m ມີເນື້ອທີ່ {a * b} m²", lambda: f"ເນື້ອທີ່ຮູບສີ່ແຈສາກ = {a} × {b} = {a * b} {self.pick(['ຊມ²', 'cm²', 'ມ²', 'm²'])}",
            lambda: f"ດິນຕອນນີ້ມີເນື້ອທີ່ {v} {self.pick(['ມ²', 'm²'])}, ລາຄາ {self.money()} ກີບ/{self.pick(['ມ²', 'm²'])}", lambda: f"{a}² = {a} × {a} = {a * a}", lambda: f"{a}² + {b}² = {a * a + b * b}",
        ]
        volume = [
            lambda: f"ບໍລິມາດ {v} {cu}", lambda: f"ບໍລິມາດ = {a} × {b} × {c} = {a * b * c} {self.pick(['ຊມ³', 'cm³'])}", lambda: f"ນ້ຳ {v} {self.pick(['ມ³', 'm³'])} ລາຄາ {self.money()} ກີບ",
            lambda: f"ຄວາມໜາແໜ້ນ {self.n(1, 19)},{self.n(1, 9)} g/cm³", lambda: f"ໄມ້ {v} {self.pick(['ມ³', 'm³'])} ຈາກແຂວງ {prov}", lambda: f"{c}³ = {c} × {c} × {c} = {c ** 3}",
        ]
        chemistry = [
            lambda: f"{gas} ({GASES[gas]})", lambda: f"{gas} ({GASES[gas]}) ແລະ {gas2} ({GASES[gas2]})", lambda: f"{gas} ມີສູດເຄມີ {GASES[gas]}", lambda: f"{self.n(1, 20)}. ສູດເຄມີຂອງ {gas} ແມ່ນ {GASES[gas]}.",
            lambda: f"{f}, {g} ແລະ {h}", lambda: f"{f} {self.n(2, 98)}%, {g} {self.n(2, 98)}%", lambda: f"ທາດອາຍ {self.pick(['CO₂', 'NO₂', 'SO₂', 'O₂', 'N₂'])} {v} ໂຕນ ໃນປີ {self.n(1990, 2026)}",
            lambda: f"{f} ຈຳນວນ {self.n(1, 500)} g ແລະ {g} ຈຳນວນ {self.n(1, 500)} g", lambda: self.pick(REACTIONS), lambda: f"{self.n(1, 20)}) {self.pick(REACTIONS)}",
        ]
        maths = [lambda: f"{a} × {c} = {a * c}", lambda: f"{self.n(1, 20)}. {a} × {c} = ... {b} × {c} = ...", lambda: f"{c} × {a} = {a} × {c}", lambda: f"({a} + {b}) × {c} = {(a + b) * c}"]
        return self.pick(self.pick([area, volume, chemistry, chemistry, maths]))()


def broken(l):
    """The label cannot match the image: doubled mark, loose mark, or Lao digits inside a web address or code."""
    return bool(re.search(r"([ັິ-ູົ່-ໍ])\1|(^|\s)[ັິ-ຼ່-ໍ]|[A-Za-z][໐-໙]|[໐-໙][A-Za-z]", l)
                or (re.search("https?:|www\\.", l) and re.search("[໐-໙]", l)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--avoid", nargs="*", type=Path, default=[], help="folders with benchmark labels to keep out of the text")
    args = ap.parse_args()
    rng = random.Random(23)
    old = read(CORPUS / "train_100k.txt")
    boost = read(CORPUS / "train_boost_5k.txt")
    known = set("".join(old[:HALF] + boost)) | NEW_SIGNS
    held = [l for n in ("val_10k", "test_novel", "test_old_style") for l in read(CORPUS / f"{n}.txt")]
    held += [f.read_text(encoding="utf-8").strip() for d in ("real_law_ft", "test_law") for f in (ROOT / "data/colab" / d).glob("*.gt.txt")]
    avoid = []
    for d in args.avoid:
        labels = sorted(d.glob("*.gt.txt")) + sorted(d.glob("*.pred.txt"))
        assert labels, f"no labels in {d}"
        avoid += [f.read_text(encoding="utf-8").strip() for f in labels]
    avoid_bank = {h for l in avoid for h in pieces(l)}
    held += avoid
    held_set, bank = set(held), {h for l in held for h in pieces(l)}
    ok = lambda l: (2 <= len(l) <= MAX_LEN and not broken(l) and set(l) <= known and not any(h in bank for h in pieces(l))
                    and (len(l) < LONG or l not in held_set))

    train = read(CORPUS / "train.txt")
    used = set(read(CORPUS / "train_200k.txt")) | set(boost)
    pool = [l for l in dict.fromkeys(train) if l not in used]
    rng.shuffle(pool)
    tests = {  # what makes an unused real line useful
        "number": [r"^ມາດຕາ \d", r"^\d{1,2}\. ?[ກ-ໝ]", r"ວັນທີ \d", r"[1-9]0"],
        "lower vowel": [r"(?:[^ຸູ]*[ຸູ]){4}"],
        "symbol": [r"[ກ-ໝ].*,.*,.*[;.]$", r"[ກ-ໝ].*,.*,"],
    }
    taken = set()

    def real(kind):
        out, wants = [], tests[kind]
        for i, pat in enumerate(wants):
            target = REAL[kind] * (i + 1) // len(wants)
            for l in pool:
                if len(out) == target:
                    break
                if l not in taken and re.search(pat, l) and (kind != "number" or not re.search("[໐-໙]", l)) and ok(l):
                    taken.add(l)
                    out.append(l)
        assert len(out) == REAL[kind], (kind, len(out))
        return out

    counts = Counter(t for l in train for t in re.findall("[\u0E80-\u0EFF]+", l))
    words = [w for w in read(CORPUS / "lao_dict.txt") if re.fullmatch("[ກ-ໝ]{3,12}", w) and counts[w] >= 5 and not broken(w)]
    make, seen = Maker(rng, words), set(old)
    kinds = {"textbook": make.textbook, "ID card": make.id_card, "invoice": make.invoice, "bill": make.bill, "science signs": make.science}

    lines, summary, samples = [], Counter(), {k: [] for k in kinds}
    rare = {c for c, n in Counter("".join(old)).items() if n < 200}
    for half in (old[:HALF], old[HALF:]):
        new = []
        for kind in REAL:
            got = real(kind)
            new += got
            summary[kind] += len(got)
        short = Counter()
        for kind, fn in kinds.items():
            got = []
            while len(got) < (SCIENCE if fn == make.science else DOCS):
                l = normalize_lao_text(fn()).strip()
                if not ok(l) or (l in seen if len(l) >= LONG else short[l] >= SHORT_REPEAT):
                    continue
                seen.add(l)
                short[l] += 1
                got.append(l)
            new += got
            summary[kind] += len(got)
            samples[kind] += got
        good = [l for l in half if not broken(l) and not (len(l) >= LONG and l in held_set) and not any(h in avoid_bank for h in pieces(l))]
        summary["old lines dropped"] += len(half) - len(good)
        rng.shuffle(good)
        good.sort(key=lambda l: not (set(l) & rare))  # keep every line that has a rare character
        keep = good[:HALF - len(new)]
        summary["old lines kept"] += len(keep)
        part = keep + new
        rng.shuffle(part)
        assert len(part) == HALF
        lines += part

    for name, n in (("train_50k_v2", HALF), ("train_100k_v2", 2 * HALF)):
        (CORPUS / f"{name}.txt").write_text("".join(l + "\n" for l in lines[:n]), encoding="utf-8")
    print(f"{len(words):,} dictionary words used in textbook lines")
    for k, v in summary.items():
        print(f"{k:34s}{v:8,d}")
    for kind, got in samples.items():
        print(f"\n{kind}")
        for l in rng.sample(got, 14):
            print("   ", l)


if __name__ == "__main__":
    main()
