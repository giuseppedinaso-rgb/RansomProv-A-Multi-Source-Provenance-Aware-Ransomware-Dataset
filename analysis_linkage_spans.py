#!/usr/bin/env python3
"""Ampiezza temporale degli eventi v1.0 (piano di revisione, P0 record linkage).

Regola implementata in stage4_events.py (v1.0, WINDOW = 3):
  1. identita' della vittima: union-find sulle chiavi nome/dominio, per gang
     (non usa le date);
  2. dentro ogni vittima-gang, i record di ransomfeed e ransomware.live in ordine
     di data aprono un nuovo evento quando distano piu' di 3 giorni dal record
     PRECEDENTE (concatenamento: l'ampiezza dell'evento puo' superare 3 giorni);
  3. ogni post RansomLook si attacca all'evento della stessa vittima-gang con la
     data di apertura piu' vicina, SENZA limite di distanza; solo i post senza
     eventi delle fonti ricche formano eventi propri (con la stessa regola del punto 2).

Misure: ampiezza (max - min) delle date dei record di fonti ricche, ampiezza con
RansomLook, distanza di ogni post RansomLook dalla data dell'evento.
Uscita: build/report_linkage_spans.json
"""
import json, os
from collections import defaultdict
from pathlib import Path
import pandas as pd

U = Path(os.environ.get("UNIFIED_V10", "build/unified_v1.0.json"))   # record v1.0 (stadio 3)
R2E = Path("build/record_to_event_v1.0.json")
EV = Path("release_v1.0/events_observed.csv")

uni = pd.read_json(U, orient="records", convert_dates=["discovered"])[["source", "source_id", "discovered", "gang"]]
uni["discovered"] = pd.to_datetime(uni.discovered, errors="coerce").dt.normalize()
uni = uni.drop_duplicates(["source", "source_id"])
m = pd.DataFrame(json.load(open(R2E))).drop_duplicates(["source", "source_id"])
df = m.merge(uni, on=["source", "source_id"], how="left")
assert df.discovered.notna().all()
ev = pd.read_csv(EV, usecols=["event_id", "discovered", "n_sources"])
ev["discovered"] = pd.to_datetime(ev.discovered)

rich = df[df.source != "ransomlook"]
look = df[df.source == "ransomlook"]

def spans(g):
    s = g.groupby("event_id").discovered.agg(["min", "max", "size"])
    return (s["max"] - s["min"]).dt.days, s["size"]

rs, rn = spans(rich)
alls, _ = spans(df)
multi = rn[rn > 1].index
rsm = rs.loc[multi]

# RansomLook: distanza dalla data dell'evento, solo per eventi che hanno record ricchi
has_rich = set(rich.event_id)
lk = look[look.event_id.isin(has_rich)].merge(ev[["event_id", "discovered"]], on="event_id", suffixes=("", "_ev"))
dist = (lk.discovered - lk.discovered_ev).dt.days.abs()

def share(s, t):
    return {"n": int((s > t).sum()), "pct": round(100 * (s > t).mean(), 2)}

rep = {
    "events": int(ev.event_id.nunique()),
    "events_with_2plus_rich_records": int(len(multi)),
    "rich_span_days_on_multi": {"median": float(rsm.median()), "p95": float(rsm.quantile(.95)), "max": int(rsm.max()),
                                 **{f"gt{t}": share(rsm, t) for t in (3, 7, 14, 30)}},
    "rich_span_gt3_over_all_events": share(rs.reindex(ev.event_id, fill_value=0), 3),
    "ransomlook_posts_attached_to_rich_events": int(len(lk)),
    "ransomlook_distance_days": {"median": float(dist.median()), "p95": float(dist.quantile(.95)), "max": int(dist.max()),
                                 **{f"gt{t}": share(dist, t) for t in (3, 7, 30, 365)}},
    "events_with_a_ransomlook_post_gt30d": int(lk[dist.values > 30].event_id.nunique()),
    "span_all_sources_gt30_over_all_events": share(alls.reindex(ev.event_id, fill_value=0), 30),
    "largest_events_records": rn.sort_values(ascending=False).head(5).to_dict(),
}
json.dump(rep, open("build/report_linkage_spans.json", "w"), indent=2, default=str)
print(json.dumps(rep, indent=2, default=str))

# distanza RansomLook per anno del post RansomLook: le date RansomLook prima del 2022
# sono ricostruite a posteriori (stage4_events.py, punto 3)
lk["year"] = lk.discovered.dt.year
by_year = lk.assign(gt30=dist.values > 30).groupby("year").gt30.agg(["size", "sum", "mean"])
by_year["mean"] = (100 * by_year["mean"]).round(1)
print(by_year)
far = lk[dist.values > 30]
print("posts >30d:", len(far), "of which RansomLook date before 2022:", int((far.year < 2022).sum()),
      "| event date before 2022:", int((far.discovered_ev.dt.year < 2022).sum()))
rep["ransomlook_gt30_by_post_year"] = {int(y): {"posts": int(r["size"]), "gt30": int(r["sum"]), "pct": float(r["mean"])} for y, r in by_year.iterrows()}
# eventi che sarebbero solo-RansomLook se il post lontano formasse un evento proprio
rep["ransomlook_gt30_posts_rl_before_2022"] = int((far.year < 2022).sum())
json.dump(rep, open("build/report_linkage_spans.json", "w"), indent=2, default=str)

# variante: un post RansomLook si attacca solo se dista <= 30 giorni; altrimenti
# forma eventi propri (concatenamento a 3 giorni dentro lo stesso evento d'origine)
new_events = 0
for e, g in far.sort_values("discovered").groupby("event_id"):
    last = None
    for d in g.discovered:
        if last is None or (d - last).days > 3:
            new_events += 1
        last = d
rl_only_now = int((ev.n_sources == 1).sum())  # informativo
rep["variant_ransomlook_max30d"] = {"extra_events": new_events, "events_total": int(ev.event_id.nunique()) + new_events,
                                    "pct_more": round(100 * new_events / ev.event_id.nunique(), 2)}
print(rep["variant_ransomlook_max30d"])
json.dump(rep, open("build/report_linkage_spans.json", "w"), indent=2, default=str)
