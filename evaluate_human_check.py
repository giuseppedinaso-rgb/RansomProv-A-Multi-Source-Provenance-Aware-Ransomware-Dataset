#!/usr/bin/env python3
"""Misure del controllo umano dell'audit (paper ICISSP, contesto §8.1).

Legge audit/human_check/annotatore_A e annotatore_B (.xlsx se c'e' openpyxl,
altrimenti .csv), la chiave e, se esiste, consenso.csv (colonne case,label:
giudizio concordato sui casi in cui A e B non sono d'accordo).

Calcola:
  1. accordo tra annotatori: % e kappa di Cohen sulle tre etichette;
  2. accordo umani-agenti: % e kappa tra giudizio umano finale e verdetto
     degli agenti, sui casi decisi (correct / wrong) sia dagli umani sia dagli
     agenti; a parte, lo stesso calcolo su tutti i casi con le tre etichette;
  3. precisione verificata dagli umani: quota di 'correct' sui casi decisi,
     con intervallo di Wilson al 95%; anche per regola (n = 9, solo indicativa).
Giudizio finale: quello comune se A = B; altrimenti quello di consenso.csv;
senza consenso il caso resta 'unsure' (escluso dai denominatori).
Uscita: audit/human_check/report.json e testo a schermo.
"""
import csv, json, math, sys
from collections import Counter
from pathlib import Path

HC = Path(__file__).resolve().parent / "audit" / "human_check"   # funziona da qualsiasi cartella
LABELS = ("correct", "wrong", "unsure")


def read(name):
    x = HC / f"{name}.xlsx"
    if x.exists():
        try:
            from openpyxl import load_workbook
        except ImportError:
            sys.exit(f"{x.name} trovato ma openpyxl non e' installato: python3 -m pip install --user openpyxl")
        ws = load_workbook(x, read_only=True).active
        it = ws.iter_rows(values_only=True); head = [str(h) for h in next(it)]
        return [dict(zip(head, ["" if v is None else str(v) for v in r])) for r in it if any(r)]
    return list(csv.DictReader(open(HC / f"{name}.csv", encoding="utf-8")))


def norm(v):
    v = (v or "").strip().lower()
    return v if v in LABELS else ""


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round((c - h) * 100, 1), round((c + h) * 100, 1)]


def main():
    A = {r["case"]: norm(r["label"]) for r in read("annotatore_A")}
    B = {r["case"]: norm(r["label"]) for r in read("annotatore_B")}
    key = {r["case"]: r for r in csv.DictReader(open(HC / "chiave_NON_APRIRE.csv", encoding="utf-8"))}
    cons = {}
    if (HC / "consenso.csv").exists():
        cons = {r["case"]: norm(r["label"]) for r in csv.DictReader(open(HC / "consenso.csv", encoding="utf-8"))}

    missing = [c for c in key if not A.get(c) or not B.get(c)]
    if missing:
        sys.exit(f"casi senza etichetta valida (correct/wrong/unsure): {sorted(missing, key=int)}")

    cases = sorted(key, key=int)
    a = [A[c] for c in cases]; b = [B[c] for c in cases]
    disagree = [c for c in cases if A[c] != B[c]]
    final = {c: A[c] if A[c] == B[c] else (cons.get(c) or "unsure") for c in cases}

    dec = [c for c in cases if final[c] in ("correct", "wrong")]
    both = [c for c in dec if key[c]["label_ai"] in ("correct", "wrong")]   # decisi da umani e agenti
    h = [final[c] for c in both]; ag = [key[c]["label_ai"] for c in both]
    h3 = [final[c] for c in cases]; ag3 = [key[c]["label_ai"] for c in cases]
    k_ok = sum(final[c] == "correct" for c in dec)

    by_rule = {}
    for c in dec:
        by_rule.setdefault(key[c]["rule"], []).append(final[c] == "correct")

    rep = {
        "n_cases": len(cases),
        "inter_annotator": {"agree_pct": round(100 * (len(cases) - len(disagree)) / len(cases), 1),
                            "kappa": kappa(a, b), "disagreements": disagree,
                            "resolved_by_consensus": [c for c in disagree if cons.get(c)]},
        "human_vs_agents": {"n": len(both), "agree_pct": round(100 * sum(x == y for x, y in zip(h, ag)) / len(both), 1) if both else None,
                            "kappa": kappa(h, ag),
                            "all_three_labels": {"n": len(cases), "agree_pct": round(100 * sum(x == y for x, y in zip(h3, ag3)) / len(cases), 1),
                                                 "kappa": kappa(h3, ag3)},
                            "confusion_human_agent": {f"{x}|{y}": n for (x, y), n in Counter(zip(h, ag)).items()}},
        "human_precision": {"n_decided": len(dec), "correct": k_ok, "unsure": len(cases) - len(dec),
                            "precision_pct": round(100 * k_ok / len(dec), 1) if dec else None, "ci95": wilson(k_ok, len(dec))},
        "by_rule": {r: {"n": len(v), "correct": sum(v)} for r, v in sorted(by_rule.items())},
    }
    json.dump(rep, open(HC / "report.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))
    print(f"\n-> {HC / 'report.json'}")
    open_ = [c for c in disagree if not cons.get(c)]
    if open_:
        print(f"\n{len(open_)} casi in disaccordo senza consenso: compilare la colonna label in {HC / 'consenso.csv'} e rilanciare."
              "\nFinche' restano aperti valgono come 'unsure': i risultati sono provvisori.")


if __name__ == "__main__":
    main()
