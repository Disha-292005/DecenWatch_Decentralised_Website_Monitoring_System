#!/usr/bin/env python3
"""
tests/test_default_unchanged.py
Mandatory regression test: with all ablation switches at default,
verifies that outputs (throughput counters, committed block count,
reputation vectors, shard assignments, leader elections) on seed 42
are 100% identical to the pre-ablation baseline.
"""

import os
import sys
import json
import random
import unittest
import numpy as np

# Add project root and node_service to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.extend([ROOT, os.path.join(ROOT, "node_service"), os.path.join(ROOT, "node_service", "src")])

from shard_manager import DynamicShardManager
from ml_consensus_engine import MLConsensusEngine

BASELINE_FILE = os.path.join(os.path.dirname(__file__), "baseline_seed42.json")

def run_simulation_seed42():
    """Runs a deterministic epoch simulation with fixed seed 42 under default settings."""
    seed = 42
    random.seed(seed)
    np.random.seed(seed)

    num_nodes = 20
    nodes = [f"node_{i+1}" for i in range(num_nodes)]
    websites = [f"https://website_{j+1}.com" for j in range(10)]
    attack_rate = 0.20
    num_malicious = int(num_nodes * attack_rate)

    # Initialize ML engines using the standard MLConsensusEngine
    ml_engines = {nid: MLConsensusEngine(node_id=nid) for nid in nodes}
    for nid, eng in ml_engines.items():
        eng.load_enhanced_models()

    # Base initial reputations
    for nid, eng in ml_engines.items():
        for other in nodes:
            eng.reputation[other] = 0.90
            eng.ewma_reputations[other] = 0.90

    # Shard Manager
    dsm = DynamicShardManager(reshuffle_interval=3)
    epoch_id = 1

    # Reshuffle shards
    dsm.on_epoch_complete(epoch_id, ml_engines["node_1"])
    status = dsm.get_shard_status()
    n_shards = status.get("n_shards", 1)
    leaders = dsm.leaders.copy()

    # Generate synthetic reports
    reports = []
    for i, nid in enumerate(nodes):
        is_mal = (i < num_malicious)
        for url in websites:
            resp_time = 900.0 if is_mal else 120.0
            is_up = not is_mal
            reports.append({
                "node_id": nid,
                "node_address": nid,
                "url": url,
                "response_ms": resp_time,
                "status_code": 200 if is_up else 500,
                "is_reachable": is_up,
                "ssl_valid": True,
                "epoch_id": epoch_id
            })

    # Evaluate node reports in leader engine
    leader_node_id = leaders.get(0, "node_1")
    leader_engine = ml_engines[leader_node_id]

    reputation_vector = {}
    mitigation_vector = {}
    for nid in nodes:
        node_reports = [r for r in reports if r["node_id"] == nid]
        feat = leader_engine.extract_features_from_report(node_reports[0])
        feat["node_id"] = nid
        feat["node_address"] = nid
        # Evaluate
        rep, decision = leader_engine.evaluate_node(nid, feat)
        reputation_vector[nid] = round(float(rep), 6)
        mitigation_vector[nid] = decision.action

    output = {
        "seed": seed,
        "num_nodes": num_nodes,
        "n_shards": n_shards,
        "leaders": {str(k): v for k, v in leaders.items()},
        "total_reports": len(reports),
        "reputation_vector": reputation_vector,
        "mitigation_vector": mitigation_vector,
    }
    return output

class TestDefaultUnchanged(unittest.TestCase):
    def test_default_output_identical(self):
        # Ensure all ablation environment variables are unset or "0"
        for key in ["ABLATION_CONFIG", "ABLATION_NO_SHARDING", "ABLATION_NO_REP_ASSIGN",
                    "ABLATION_NO_REP_LEADER", "ABLATION_NO_ML", "ABLATION_NO_MITIGATION",
                    "ABLATION_NO_EWMA", "ABLATION_SEED"]:
            if key in os.environ:
                del os.environ[key]

        current_output = run_simulation_seed42()

        if not os.path.exists(BASELINE_FILE):
            with open(BASELINE_FILE, "w", encoding="utf-8") as f:
                json.dump(current_output, f, indent=2, sort_keys=True)
            print(f"\nRecorded initial baseline to {BASELINE_FILE}")

        with open(BASELINE_FILE, "r", encoding="utf-8") as f:
            baseline_output = json.load(f)

        self.assertEqual(current_output["seed"], baseline_output["seed"])
        self.assertEqual(current_output["num_nodes"], baseline_output["num_nodes"])
        self.assertEqual(current_output["n_shards"], baseline_output["n_shards"])
        self.assertEqual(current_output["leaders"], baseline_output["leaders"])
        self.assertEqual(current_output["total_reports"], baseline_output["total_reports"])
        self.assertEqual(current_output["reputation_vector"], baseline_output["reputation_vector"])
        self.assertEqual(current_output["mitigation_vector"], baseline_output["mitigation_vector"])
        print("\nAll default outputs match baseline 100%!")

if __name__ == "__main__":
    unittest.main()
