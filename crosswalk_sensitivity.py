#!/usr/bin/env python3
"""Sensitivity of the sector crosswalk to its two thresholds.

Reads sector_crosswalk.json, which stores for each Ransomfeed label the number
of (event, label, class) co-occurrences with ransomware.live (n), the most
frequent class and its share (purity). For each threshold pair it counts the
labels that qualify for the automatic mapping, and how many of them would get a
class different from the released crosswalk. Prints a Markdown table.
"""
import json

cw = json.load(open("sector_crosswalk.json", encoding="utf-8"))["crosswalk"]
labels = {k: v for k, v in cw.items() if v["method"] in ("empirical", "manual")}
top = lambda v: v["target"] if v["method"] == "empirical" else v["empirical"]
total = sum(v["n"] for v in labels.values())

print("| min events | min share | labels qualifying | events covered % | labels changing class | events affected | % |")
print("|---|---|---|---|---|---|---|")
for n_min in (10, 20, 30, 50):
    for share in (0.4, 0.5, 0.6, 0.7):
        auto = [v for v in labels.values() if v["n"] >= n_min and v["purity"] >= share]
        diff = [v for v in auto if top(v) != v["target"]]
        cov, aff = sum(v["n"] for v in auto), sum(v["n"] for v in diff)
        print(f"| {n_min} | {share} | {len(auto)} | {100*cov/total:.1f} | {len(diff)} | {aff} | {100*aff/total:.1f} |")

big = [v for v in labels.values() if v["method"] == "manual" and v["n"] >= 20]
print(f"\nEvents used: {total}. Hand-mapped labels with at least 20 events: {len(big)}; "
      f"in {sum(top(v) == v['target'] for v in big)} the class chosen by hand is also the most frequent one.")
