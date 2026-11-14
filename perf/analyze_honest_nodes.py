"""
perf/analyze_honest_nodes.py

Compares per-epoch features, base latencies, and flag conditions for:
node_1, node_4, node_12 (often flagged) vs node_2, node_3 (never flagged).
Uses a temporary directory for any node objects so cluster logs are never touched.
"""

import os
import sys
import json
import random
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.join(REPO_ROOT, "node_service") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "node_service"))

from perf.run_shadow_cluster import TARGET_URLS, NODE_ROLES
from node_service.src.ml_consensus_engine import EnhancedMLConsensusEngine

# 1. Base latencies inspection
print("=" * 80)
print("1. BASE LATENCY COMPARISON ACROSS TARGETS (ms)")
print("=" * 80)
target_nodes = ["node_1", "node_4", "node_12", "node_2", "node_3"]

base_lats = {}
for nid in target_nodes:
    rng = random.Random(hash(nid) & 0xffffffff)
    lats = {u.replace("https://", "").replace(".com", "").replace(".org", "").replace("/get", ""): rng.uniform(45.0, 95.0) for u in TARGET_URLS}
    base_lats[nid] = lats

lat_df = pd.DataFrame(base_lats)
print(lat_df)
print("\nSummary Statistics of Base Latencies:")
summary = pd.DataFrame({
    "Mean (ms)": lat_df.mean(),
    "Std Dev (ms)": lat_df.std(),
    "Variance (ms^2)": lat_df.var(),
    "Min (ms)": lat_df.min(),
    "Max (ms)": lat_df.max(),
    "Spread (Max-Min)": lat_df.max() - lat_df.min()
})
print(summary)
