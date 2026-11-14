import os
import sys
import random
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from perf.run_shadow_cluster import TARGET_URLS, NODE_ROLES
from node_service.src.ml_consensus_engine import EnhancedMLConsensusEngine

target_nodes = ["node_1", "node_4", "node_12", "node_2", "node_3"]

# Re-simulate report generation exactly as run_shadow_cluster did
# to inspect the exact feature buffer values
base_latencies = {}
for nid in target_nodes:
    rng = random.Random(hash(nid) & 0xffffffff)
    base_latencies[nid] = {url: rng.uniform(45.0, 95.0) for url in TARGET_URLS}

features_by_node = {nid: [] for nid in target_nodes}

# Run 305 epochs
engine = EnhancedMLConsensusEngine(node_id="observer", alpha=0.3)
random.seed(42)

for epoch in range(1, 306):
    reports = []
    for nid in target_nodes:
        for url in TARGET_URLS:
            base_ms = base_latencies[nid][url]
            noise = random.uniform(0.96, 1.04)
            ms = base_ms * noise
            rep = {
                "node_id": nid,
                "url": url,
                "response_ms": ms,
                "status_code": 200,
                "is_reachable": True,
                "ssl_valid": True,
                "epoch_id": epoch
            }
            reports.append(rep)
            
    # Extract features using consensus engine
    node_feats = engine._extract_features_from_reports(reports)
    for nid in target_nodes:
        features_by_node[nid].append(node_feats[nid])

# Now compute summary statistics for each feature
feat_names = [
    "failure_rate", "peer_agreement_rate", 
    "avg_latency", "std_latency", "latency_var", "p95_latency", "max_latency",
    "skewness", "kurtosis", "rt_consistency"
]

rows = []
for nid in target_nodes:
    df_f = pd.DataFrame(features_by_node[nid])
    row = {"Node ID": nid}
    for fn in feat_names:
        row[f"{fn}_mean"] = df_f[fn].mean()
        row[f"{fn}_max"] = df_f[fn].max()
    rows.append(row)

res_df = pd.DataFrame(rows)
print(res_df.to_string())

