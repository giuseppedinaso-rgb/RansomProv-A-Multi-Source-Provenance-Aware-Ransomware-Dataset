#!/usr/bin/env python3
"""Campione per il controllo umano dell'audit (paper ICISSP, contesto §8.1).

Popolazione: i valori dell'audit (audit/label_C_imputed.csv) delle 8 regole della
Tabella precision, cioe' 8 x 30 = 240 valori. I 30 valori dal sito live sono
esclusi, perche' la tabella riporta solo archive.org.

Dimensione: formula di Cochran per stimare una proporzione, con correzione per
popolazione finita. Ipotesi piu' prudente p = 0.5, margine +-10 punti, 95%:
  n0 = z^2 p (1-p) / e^2 = 96.04;   n = n0 / (1 + (n0 - 1) / N) = 68.8 -> 69.
Allocazione: stratificata proporzionale per regola. Ogni regola ha 30 valori,
quindi l'allocazione e' uguale: 69 / 8 = 8.6, arrotondato a 9 per regola = 72.
Si campionano tutti i valori, anche quelli che gli agenti hanno lasciato
'unsure'. Il campione e' casuale dentro ogni regola, con seme fisso. L'ordine
dei casi e' mescolato, cosi' le regole non sono raggruppate.

Uscite in audit/human_check/:
  annotatore_A.xlsx, annotatore_B.xlsx  fogli ciechi (niente regola, niente verdetto)
  annotatore_A.csv,  annotatore_B.csv   stessi fogli in CSV
  chiave_NON_APRIRE.csv                 caso -> riga originale, evento, regola, verdetto agenti
Uso: python3 make_human_check.py   (dalla cartella pipeline2026; serve openpyxl per gli xlsx)
"""
import csv, random
from pathlib import Path

import math
SEED, Z, P, E = 20261122, 1.96, 0.5, 0.10
AUDIT = Path("audit"); OUT = AUDIT / "human_check"; OUT.mkdir(exist_ok=True)

# Regole come nella Tabella precision del paper: archive.org e live sono una sola regola.
RULE = {("country", "cctld"): "country: ccTLD of domain",
        ("country", "description"): "country: country named in post",
        ("country", "site_archive"): "country: victim site",
        ("country", "llm_knowledge"): "country: LLM description/domain",
        ("country", "inherited_victim"): "country: same victim, other event",
        ("sector", "site_llm"): "sector: LLM on site text",
        ("sector", "llm_knowledge"): "sector: LLM description/domain",
        ("sector", "inherited_victim"): "sector: same victim, other event"}

rows = list(csv.DictReader(open(AUDIT / "label_C_imputed.csv", encoding="utf-8")))
key = {r["row"]: r["src"] for r in csv.DictReader(open(AUDIT / "label_C_key.csv", encoding="utf-8"))}

rng = random.Random(SEED)
by_rule = {}
for r in rows:
    rule = RULE.get((r["attribute"], key[r["row"]]))
    if rule:                                    # site_live escluso
        by_rule.setdefault(rule, []).append(r)
N = sum(len(v) for v in by_rule.values())
n0 = Z * Z * P * (1 - P) / (E * E)
n = math.ceil(n0 / (1 + (n0 - 1) / N))
PER_RULE = math.ceil(n / len(by_rule))      # allocazione proporzionale: strati uguali
assert len({len(v) for v in by_rule.values()}) == 1, "strati di dimensione diversa: usare allocazione proporzionale"
print(f"N = {N}, n0 = {n0:.2f}, n (Cochran + FPC) = {n}, {PER_RULE} per regola x {len(by_rule)} = {PER_RULE * len(by_rule)}")
sample = []
for rule in sorted(by_rule):
    pool = sorted(by_rule[rule], key=lambda r: int(r["row"]))
    for r in rng.sample(pool, PER_RULE):
        sample.append((rule, r))
rng.shuffle(sample)

BLIND = ["case", "attribute", "value", "victim", "domain", "discovered", "gang",
         "label", "correct_value", "evidence_url", "note"]
KEY = ["case", "row", "event_id", "attribute", "value", "rule", "src", "label_ai", "note_ai"]

blind, keyrows = [], []
for i, (rule, r) in enumerate(sample, 1):
    blind.append({"case": i, **{k: r[k] for k in ["attribute", "value", "victim", "domain", "discovered", "gang"]},
                  "label": "", "correct_value": "", "evidence_url": "", "note": ""})
    keyrows.append({"case": i, "row": r["row"], "event_id": r["event_id"], "attribute": r["attribute"],
                    "value": r["value"], "rule": rule, "src": key[r["row"]],
                    "label_ai": r["label_ai"], "note_ai": r["note_ai"]})

for who in "AB":
    with open(OUT / f"annotatore_{who}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, BLIND); w.writeheader(); w.writerows(blind)
with open(OUT / "chiave_NON_APRIRE.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, KEY); w.writeheader(); w.writerows(keyrows)

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
except ImportError:
    print("openpyxl assente: scritti solo i CSV")
else:
    WIDTH = {"case": 6, "attribute": 9, "value": 22, "victim": 40, "domain": 26, "discovered": 11,
             "gang": 14, "label": 10, "correct_value": 20, "evidence_url": 40, "note": 40}
    for who in "AB":
        wb = Workbook(); ws = wb.active; ws.title = f"annotatore_{who}"
        ws.append(BLIND)
        for b in blind:
            ws.append([b[c] for c in BLIND])
        fill = PatternFill("solid", fgColor="FFF2CC")
        for j, c in enumerate(BLIND, 1):
            col = ws.cell(row=1, column=j).column_letter
            ws.cell(row=1, column=j).font = Font(bold=True)
            ws.column_dimensions[col].width = WIDTH[c]
            if c in ("label", "correct_value", "evidence_url", "note"):
                for i in range(2, len(blind) + 2):
                    ws.cell(row=i, column=j).fill = fill
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="list", formula1='"correct,wrong,unsure"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"H2:H{len(blind) + 1}")
        ws.freeze_panes = "A2"
        wb.save(OUT / f"annotatore_{who}.xlsx")

from collections import Counter
print(len(sample), "casi;", Counter(k["rule"] for k in keyrows))
print("verdetti agenti:", Counter(k["label_ai"] for k in keyrows))
