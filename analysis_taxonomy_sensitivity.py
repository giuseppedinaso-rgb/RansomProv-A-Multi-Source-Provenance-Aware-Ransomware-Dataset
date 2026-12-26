#!/usr/bin/env python3
"""Sensibilita' alla tassonomia di riferimento (piano di revisione, P1).

Distribuzione dei 13 settori sugli eventi v1.0 secondo: etichetta di
ransomware.live (nativa), etichetta Ransomfeed dopo il crosswalk, soli eventi in cui
le due concordano, valori osservati uniti (regola attuale: vince ransomware.live) e
valori arricchiti. Uscita: build/report_taxonomy_sensitivity.json
"""
import csv, json, os
from collections import Counter, defaultdict

U = os.environ.get("UNIFIED_V10", "build/unified_v1.0.json")   # record v1.0 (stadio 3)
uni = {(r["source"], r["source_id"]): r for r in json.load(open(U))}
per = defaultdict(lambda: defaultdict(Counter))
for m in json.load(open("build/record_to_event_v1.0.json")):
    s = uni[(m["source"], m["source_id"])]["sector"]
    if s: per[m["event_id"]][m["source"]][s] += 1
obs = {int(r["event_id"]): r["sector"] for r in csv.DictReader(open("release_v1.0/events_observed.csv"))}
enr = {int(r["event_id"]): r["sector"] for r in csv.DictReader(open("release_v1.0/events_enriched.csv"))}

top = lambda c: c.most_common(1)[0][0] if c else None
rl = {e: top(d["ransomlive"]) for e, d in per.items() if d["ransomlive"]}
rf = {e: top(d["ransomfeed"]) for e, d in per.items() if d["ransomfeed"]}
both = [e for e in rl if e in rf]
agree = [e for e in both if rl[e] == rf[e]]
views = {
    "ransomlive_label": [rl[e] for e in rl],
    "ransomfeed_label_crosswalked": [rf[e] for e in rf],
    "both_trackers_rl_label": [rl[e] for e in both],
    "both_trackers_rf_label": [rf[e] for e in both],
    "agreement_only": [rl[e] for e in agree],
    "merged_observed": [v for v in obs.values() if v],
    "enriched": [v for v in enr.values() if v],
}
dist = {k: {s: round(100 * n / len(v), 1) for s, n in Counter(v).most_common()} for k, v in views.items()}
classes = sorted({s for d in dist.values() for s in d})
ref = dist["merged_observed"]
rep = {"n": {k: len(v) for k, v in views.items()},
       "agreement_rate_pct": round(100 * len(agree) / len(both), 1),
       "distribution_pct": dist,
       "max_abs_diff_vs_merged_observed_pts": {k: round(max(abs(d.get(s, 0) - ref.get(s, 0)) for s in classes), 1) for k, d in dist.items()},
       "top3": {k: list(d)[:3] for k, d in dist.items()}}
json.dump(rep, open("build/report_taxonomy_sensitivity.json", "w"), indent=2)
print(json.dumps({k: rep[k] for k in ("n", "agreement_rate_pct", "max_abs_diff_vs_merged_observed_pts", "top3")}, indent=1))
for s in classes:
    print(f"{s:34s}", "  ".join(f"{dist[k].get(s, 0):5.1f}" for k in views))
