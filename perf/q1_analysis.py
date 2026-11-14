import os
import re
import json
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(REPO_ROOT, "logs", "shadow_cluster")
pattern = re.compile(
    r"SHADOW_EVAL epoch=(\d+) node=(\S+) shipped_score=([\d\.\-]+) candidate_score=([\d\.\-]+) \(cand_p_honest=([\d\.\-]+)\)"
)

data = []
for i in range(1, 21):
    path = os.path.join(LOG_DIR, f"node_{i}.log")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                data.append({
                    "observer": f"node_{i}",
                    "epoch": int(m.group(1)),
                    "node": m.group(2),
                    "shipped": float(m.group(3)),
                    "cand": float(m.group(4)),
                    "p_h": float(m.group(5)),
                })

df = pd.DataFrame(data)

target_nodes = ["node_1", "node_4", "node_12", "node_2", "node_3"]

print("--- Question 1 Summary ---")
rows = []
for nid in target_nodes:
    sub = df[df["node"] == nid]
    flagged = sub[sub["cand"] < 0.8]
    distinct_eps = sorted(flagged["epoch"].unique())
    rows.append({
        "node": nid,
        "obs": len(sub),
        "cand_mean": sub["cand"].mean(),
        "cand_med": sub["cand"].median(),
        "cand_p5": sub["cand"].quantile(0.05),
        "cand_p95": sub["cand"].quantile(0.95),
        "p_h_mean": sub["p_h"].mean(),
        "p_h_min": sub["p_h"].min(),
        "flagged_obs": len(flagged),
        "flagged_frac_pct": len(flagged) / len(sub) * 100,
        "flagged_distinct_epochs": len(distinct_eps),
        "sample_epochs": str(distinct_eps[:10]) if distinct_eps else "None"
    })

res = pd.DataFrame(rows)
print(res.to_string(index=False))

