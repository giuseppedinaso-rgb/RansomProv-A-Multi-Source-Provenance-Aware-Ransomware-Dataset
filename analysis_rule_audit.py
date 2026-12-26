#!/usr/bin/env python3
"""Tabella completa dell'audit per regola (piano di revisione, P0 enrichment).

Per ogni regola della Tabella precision: valori prodotti nella release v1.0,
validazione automatica (n, precisione, IC di Wilson), audit LLM (campione,
decisi, incerti, corretti, precisione, IC) e controllo umano (casi, decisi,
corretti). Tutti i numeri vengono dai file del progetto, nessuno e' copiato a mano.
Uscite: build/report_rule_audit.json, build/report_rule_audit.md
"""
import csv, json, math
from collections import Counter
from pathlib import Path

REL = Path("release_v1.0")
AUD = Path("audit")

RULES = [  # (etichetta, attributo, src nel dataset)
    ("ccTLD of domain", "country", "cctld"),
    ("country named in post", "country", "description"),
    ("victim site (archive.org)", "country", "site_archive"),
    ("victim site (live, not in Table 3)", "country", "site_live"),
    ("LLM, description/domain", "country", "llm_knowledge"),
    ("same victim, other event", "country", "inherited_victim"),
    ("LLM on site text", "sector", "site_llm"),
    ("LLM, description/domain", "sector", "llm_knowledge"),
    ("same victim, other event", "sector", "inherited_victim"),
]
HUMAN_RULE = {"cctld": "ccTLD of domain", "description": "country named in post", "site_archive": "victim site",
              "llm_knowledge": "LLM description/domain", "inherited_victim": "same victim, other event",
              "site_llm": "LLM on site text"}


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


summary = json.load(open(REL / "release_summary.json"))["events_enriched"]
missing_obs = {"country": 37385 - summary["country_src"]["observed"], "sector": 37385 - summary["sector_src"]["observed"]}
prec = json.load(open(REL / "precision_by_src.json"))
lab = list(csv.DictReader(open(AUD / "label_C_imputed.csv", encoding="utf-8")))
key = {r["row"]: r["src"] for r in csv.DictReader(open(AUD / "label_C_key.csv", encoding="utf-8"))}
hk = list(csv.DictReader(open(AUD / "human_check" / "chiave_NON_APRIRE.csv", encoding="utf-8")))
hrep = json.load(open(AUD / "human_check" / "report.json"))

rows = []
for name, attr, src in RULES:
    produced = summary[f"{attr}_src"].get(src, 0)
    p = prec[attr][src]
    if "precision_pct" in p:
        k = round(p["precision_pct"] * p["n"] / 100)
        auto = {"n": p["n"], "precision": p["precision_pct"], "ci95": p.get("ci95") or wilson(k, p["n"])}
    else:  # llm_knowledge: due tipi di input
        auto = {t: {"n": v["n_validation"], "precision": round(100 * v["precision"], 1),
                    "ci95": wilson(round(v["precision"] * v["n_validation"]), v["n_validation"])}
                for t, v in p.items() if isinstance(v, dict) and "n_validation" in v}
    a = [r["label_ai"] for r in lab if r["attribute"] == attr and key[r["row"]] == src]
    c = Counter(a); dec = c["correct"] + c["wrong"]
    audit = {"sampled": len(a), "decided": dec, "unsure": c["unsure"], "correct": c["correct"],
             "precision": round(100 * c["correct"] / dec, 1) if dec else None, "ci95": wilson(c["correct"], dec)}
    hr = f"{attr}: {HUMAN_RULE.get(src, '')}"
    human = hrep["by_rule"].get(hr) if src != "site_live" else None
    human = ({"sampled": sum(1 for r in hk if r["rule"] == hr), "decided": human["n"], "correct": human["correct"]}
             if human else None)
    rows.append({"rule": name, "attribute": attr, "src": src, "values_produced": produced,
                 "share_of_missing_filled_pct": round(100 * produced / missing_obs[attr], 1),
                 "automatic": auto, "audit_llm": audit, "human_check": human})

json.dump(rows, open("build/report_rule_audit.json", "w"), indent=2)

def fmt_auto(x):
    if "n" in x:
        return f"{x['precision']} ({x['ci95'][0]}–{x['ci95'][1]}), n={x['n']}"
    return "; ".join(f"{t}: {v['precision']} ({v['ci95'][0]}–{v['ci95'][1]}), n={v['n']}" for t, v in x.items())

lines = ["| Attr. | Rule | Values produced | Share of observed-missing filled | Automatic precision % (95% CI), n | Audit: sampled / decided / unsure | Audit precision % (95% CI) | Human check: sampled / decided / correct |",
         "|---|---|---|---|---|---|---|---|"]
for r in rows:
    a, h = r["audit_llm"], r["human_check"]
    lines.append(f"| {r['attribute']} | {r['rule']} | {r['values_produced']:,} | {r['share_of_missing_filled_pct']}% | {fmt_auto(r['automatic'])} | "
                 f"{a['sampled']} / {a['decided']} / {a['unsure']} | {a['precision']} ({a['ci95'][0]}–{a['ci95'][1]}) | "
                 + (f"{h['sampled']} / {h['decided']} / {h['correct']}" if h else "—") + " |")
open("build/report_rule_audit.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
