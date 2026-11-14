"""
perf/analyze_q1.py

Deep inspection of:
node_1, node_4, node_12 (honest, often flagged) vs node_2, node_3 (never flagged).
Extracts:
- Exact scores and flagged epochs from logs/shadow_cluster/
- Features seen by Candidate A during consensus
- Probe targets & report counts per epoch
- Root cause breakdown
"""

import os
import re
import json
import pandas as pd
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(REPO_ROOT, "logs", "shadow_cluster")

pattern = re.compile(
    r"SHADOW_EVAL epoch=(\d+) node=(\S+) shipped_score=([\d\.\-]+) candidate_score=([\d\.\-]+) \(cand_p_honest=([\d\.\-]+)\)"
)

records = []
for i in range(1, 21):
    path = os.path.join(LOG_DIR, f"node_{i}.log")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                records.append({
                    "observer": f"node_{i}",
                    "epoch": int(m.group(1)),
                    "node": m.group(2),
                    "shipped": float(m.group(3)),
                    "cand": float(m.group(4)),
                    "p_h": float(m.group(5)),
                })

df = pd.DataFrame(records)
print(f"Total parsed records: {len(df):,}")

target_nodes = ["node_1", "node_4", "node_12", "node_2", "node_3"]
sub = df[df["node"].isin(target_nodes)]

print("\n--- Summary of Scores from Cluster Logs ---")
summary_list = []
for nid in target_nodes:
    ndf = sub[sub["node"] == nid]
    flagged = ndf[ndf["cand"] < 0.8]
    summary_list.append({
        "node": nid,
        "Total Obs": len(ndf),
        "Mean": ndf["cand"].mean(),
        "Median": ndf["cand"].median(),
        "Min": ndf["cand"].min(),
        "Max": ndf["cand"].max(),
        "p5": ndf["cand"].quantile(0.05),
        "p95": ndf["cand"].quantile(0.95),
        "Flagged (<0.80)": len(flagged),
        "Flagged Frac (%)": (len(flagged) / len(ndf)) * 100,
        "Distinct Epochs Flagged": flagged["epoch"].nunique()
    })

res_df = pd.DataFrame(summary_list)
print(res_df.to_string(index=False))

print("\n--- Distinct Flagged Epochs Breakdown ---")
for nid in ["node_1", "node_4", "node_12", "node_2", "node_3"]:
    ndf = sub[sub["node"] == nid]
    flagged = ndf[ndf["cand"] < 0.8]
    epochs = sorted(flagged["epoch"].unique())
    print(f"{nid}: {len(epochs)} epochs -> {epochs[:25]}")

