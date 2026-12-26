"""Use case 8.2: targeting profiles of the 5 most active gangs.
Views: single tracker (each of the three), merged observed, enriched."""
import json, csv, os
from collections import Counter, defaultdict

P = ""   # eseguire dalla cartella della pipeline
U = os.environ.get("UNIFIED_V10", "build/unified_v1.0.json")   # record v1.0 (stadio 3)
FIELD = "sector"

uni = {(r["source"], r["source_id"]): r for r in json.load(open(U))}
r2e = json.load(open(P + "build/record_to_event_v1.0.json"))
obs = {int(r["event_id"]): r for r in csv.DictReader(open(P + "release_v1.0/events_observed.csv"))}
enr = {int(r["event_id"]): r for r in csv.DictReader(open(P + "release_v1.0/events_enriched.csv"))}

# per-event, per-tracker values (normalised record values)
per = defaultdict(lambda: defaultdict(list))
for m in r2e:
    rec = uni[(m["source"], m["source_id"])]
    per[m["event_id"]][m["source"]].append(rec[FIELD])

gangs = Counter(r["gang"] for r in enr.values())
top = [g for g, _ in gangs.most_common(5)]

def profile(vals):
    n = len(vals); known = [v for v in vals if v]
    c = Counter(known)
    top2 = c.most_common(2)
    return dict(n=n, unknown=round(100 * (n - len(known)) / n, 1) if n else None,
                top=[(s, round(100 * k / len(known), 1)) for s, k in top2] if known else [])

out = {}
for g in top:
    ev = [e for e, r in enr.items() if r["gang"] == g]
    row = {}
    for t in ["ransomlive", "ransomfeed", "ransomlook"]:
        vals = []
        for e in ev:
            if t in per[e]:
                v = Counter(x for x in per[e][t] if x).most_common(1)
                vals.append(v[0][0] if v else None)
        row[t] = profile(vals)
    row["observed"] = profile([obs[e][FIELD] or None for e in ev])
    row["enriched"] = profile([enr[e][FIELD] or None for e in ev])
    out[g] = row
for g, row in out.items():
    print(g, gangs[g])
    for k, v in row.items(): print("   %-10s n=%-5s unk=%-5s %s" % (k, v["n"], v["unknown"], v["top"]))

print("\nRansomLook records with sector_raw:", sum(1 for r in uni.values() if r["source"]=="ransomlook" and r.get("sector_raw")))
print("\nShare of ALL gang events with a known sector, per view")
for g in top:
    N = gangs[g]; row = out[g]
    s = {k: round(100 * v["n"] * (100 - v["unknown"]) / 100 / N, 1) for k, v in row.items()}
    ev = [e for e, r in enr.items() if r["gang"] == g]
    src = Counter(enr[e]["sector_src"] for e in ev)
    print(g, N, s, dict(src))
