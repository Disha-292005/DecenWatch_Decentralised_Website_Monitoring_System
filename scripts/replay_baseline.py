#!/usr/bin/env python3
"""
scripts/replay_baseline.py
==========================
Hermetic, deterministic replay script for DecenWatch ML Consensus Engine.

Guarantees:
- Pure in-memory execution (no state_file reads or writes)
- Fixed random seed for synthetic streams
- Direct pipeline execution: serialized MonitoringReport dicts -> extract_features_from_report -> calculate_batch_reputation -> apply_ewma_smoothing -> apply_mitigation_policy
- Validates fixture assertions (ms-scale avg_latency and exact failure_rate)
- Generates regression baseline CSVs (evidence/replay_baseline_scores.csv and evidence/transient_bad_epochs.csv)
"""

import os
import sys
import csv
import hashlib
import numpy as np

# Ensure clean imports from repository root
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "node_service", "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "node_service"))

from ml_consensus_engine import MLConsensusEngine

def create_hermetic_engine(node_id="node_leader"):
    """Instantiate MLConsensusEngine with state persistence disabled."""
    engine = MLConsensusEngine(node_id=node_id)
    engine.state_file = None
    engine.save_state = lambda: None
    engine.load_state = lambda: None
    engine.load_monitoring_history = lambda: None
    engine.ewma_reputations = {}
    engine.reputation = {}
    engine.reputation_history = {node_id: []}
    engine.node_latencies = {}
    engine.node_failures = {}
    return engine

def test_fixture_assertion():
    """Verify extract_features_from_report on a known fixture."""
    engine = create_hermetic_engine("test_fixture")
    
    # 10 success reports @ 250ms + 2 failed reports @ -1ms (status 500)
    reports = []
    for i in range(10):
        reports.append({
            "url": f"https://example.com/page{i}",
            "epoch_id": 1,
            "response_ms": 250.0,
            "status_code": 200,
            "ssl_valid": True,
            "content_hash": "hash_ok",
            "is_reachable": True,
            "node_address": "test_node",
            "node_id": "test_node",
            "timestamp": 1000.0 + i
        })
    for i in range(2):
        reports.append({
            "url": f"https://example.com/fail{i}",
            "epoch_id": 1,
            "response_ms": -1.0,
            "status_code": 500,
            "ssl_valid": False,
            "content_hash": "",
            "is_reachable": False,
            "node_address": "test_node",
            "node_id": "test_node",
            "timestamp": 1010.0 + i
        })
    
    feat = None
    for r in reports:
        feat = engine.extract_features_from_report(r)
        
    assert feat is not None, "Feature extraction returned None"
    # 2 failures out of 12 reports = 2/12 = 0.166666...
    assert abs(feat['failure_rate'] - (2.0 / 12.0)) < 1e-4, f"Unexpected failure_rate: {feat['failure_rate']}"
    # Latency should be in ms scale around 250ms
    assert 200.0 <= feat['avg_latency'] <= 300.0, f"Unexpected avg_latency: {feat['avg_latency']}"
    print("[OK] Fixture assertion passed: failure_rate=0.1667, avg_latency in ms scale.")

def run_hermetic_replay(output_csv="evidence/replay_baseline_scores.csv", n_epochs=12, seed=42):
    """Replays deterministic MonitoringReport streams over 12 epochs."""
    engine = create_hermetic_engine("node_leader")
    rng = np.random.RandomState(seed)
    
    nodes = ["node_1", "node_2", "node_3", "node_4"]
    records = []
    urls = [f"https://service.org/endpoint_{k}" for k in range(10)]
    
    for epoch in range(1, n_epochs + 1):
        epoch_features = []
        for node in nodes:
            for u in urls:
                if node == "node_1": # Honest fast
                    lat = float(rng.lognormal(mean=5.5, sigma=0.2)) # ~240ms
                    status = 200
                    reach = True
                elif node == "node_2": # Honest internet
                    lat = float(rng.lognormal(mean=7.5, sigma=0.3)) # ~1800ms
                    status = 200
                    reach = True
                elif node == "node_3": # Flaky honest (15% HTTP 500 drops)
                    if rng.random_sample() < 0.15:
                        lat = -1.0
                        status = 500
                        reach = False
                    else:
                        lat = float(rng.lognormal(mean=7.3, sigma=0.3)) # ~1500ms
                        status = 200
                        reach = True
                elif node == "node_4": # Blatant attacker (10-20s latency, fake down)
                    if rng.random_sample() < 0.35:
                        lat = -1.0
                        status = 0
                        reach = False
                    else:
                        lat = float(rng.uniform(10000, 20000))
                        status = 200
                        reach = True
                
                rep = {
                    "url": u,
                    "epoch_id": epoch,
                    "response_ms": lat,
                    "status_code": status,
                    "ssl_valid": reach,
                    "content_hash": "hash" if reach else "",
                    "is_reachable": reach,
                    "node_address": node,
                    "node_id": node,
                    "timestamp": 1000.0 + epoch * 60 + rng.uniform(0, 10)
                }
                feat = engine.extract_features_from_report(rep)
            epoch_features.append(feat)
            
        raw_reps = engine.calculate_batch_reputation(epoch_features)
        assert engine.meta_model is not None, "engine.meta_model must not be None (meta-learner path required)"
        branch = "meta-learner" if engine.meta_model is not None else "weighted-heuristic"
        for i, node in enumerate(nodes):
            raw = float(raw_reps[i])
            ewma = float(engine.apply_ewma_smoothing(node, raw))
            decision = engine.apply_mitigation_policy(ewma, node)
            scores = engine.last_batch_scores.get(node, {})
            
            records.append({
                "epoch": epoch,
                "node": node,
                "rf_prob_honest": float(scores.get("rf_prob_honest", 0.0)),
                "iso_norm": float(scores.get("iso_norm", 0.0)),
                "graph_anomaly": float(scores.get("graph_anomaly", 0.0)),
                "raw_rep": raw,
                "ewma_rep": ewma,
                "tier": decision.shard,
                "action": decision.action,
                "failure_rate": float(epoch_features[i].get("failure_rate", 0.0)),
                "branch": branch,
            })
            
    out_path = os.path.join(ROOT_DIR, output_csv)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = ["epoch", "node", "rf_prob_honest", "iso_norm", "graph_anomaly", "raw_rep", "ewma_rep", "tier", "action", "failure_rate", "branch"]
    
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write("# Data Source: SIMULATED (deterministic seed 42)\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
        
    with open(out_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    print(f"Replay baseline written to {out_path} (SHA256: {sha256})")
    return records, sha256

def run_transient_bad_probes_scenario(output_csv="evidence/transient_bad_epochs.csv"):
    """Demonstrates honest nodes experiencing 1, 2, and 3 consecutive bad epochs from prior 1.0."""
    engine = create_hermetic_engine("transient_sim")
    records = []
    
    # 3 honest nodes with transient bad probes:
    # node_bad1: bad on epoch 1, healthy on epochs 2..6
    # node_bad2: bad on epochs 1..2, healthy on epochs 3..6
    # node_bad3: bad on epochs 1..3, healthy on epochs 4..6
    nodes = ["node_bad1", "node_bad2", "node_bad3"]
    
    for epoch in range(1, 7):
        features = []
        for node in nodes:
            is_bad = False
            if node == "node_bad1" and epoch == 1:
                is_bad = True
            elif node == "node_bad2" and epoch in [1, 2]:
                is_bad = True
            elif node == "node_bad3" and epoch in [1, 2, 3]:
                is_bad = True
                
            if is_bad:
                # Simulated bad probe (100% failure or timeout)
                feat = {
                    "node_id": node,
                    "node_address": node,
                    "avg_latency": 15000.0,
                    "latency_var": 500.0,
                    "std_latency": 22.0,
                    "skewness": 0.0,
                    "kurtosis": 0.0,
                    "p95_latency": 16000.0,
                    "max_latency": 18000.0,
                    "failure_rate": 1.0,
                }
            else:
                # Normal healthy monitoring
                feat = {
                    "node_id": node,
                    "node_address": node,
                    "avg_latency": 250.0,
                    "latency_var": 50.0,
                    "std_latency": 7.0,
                    "skewness": 0.0,
                    "kurtosis": 0.0,
                    "p95_latency": 280.0,
                    "max_latency": 310.0,
                    "failure_rate": 0.0,
                }
            features.append(feat)
            
        raw_reps = engine.calculate_batch_reputation(features)
        for i, node in enumerate(nodes):
            raw = float(raw_reps[i])
            ewma = float(engine.apply_ewma_smoothing(node, raw))
            decision = engine.apply_mitigation_policy(ewma, node)
            records.append({
                "epoch": epoch,
                "node": node,
                "raw_rep": raw,
                "ewma_rep": ewma,
                "tier": decision.shard,
                "action": decision.action,
            })
            
    out_path = os.path.join(ROOT_DIR, output_csv)
    fieldnames = ["epoch", "node", "raw_rep", "ewma_rep", "tier", "action"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write("# Data Source: SIMULATED Transient Bad Probes\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
        
    print("\n=== Transient Bad Probes Recovery Table ===")
    print("| Epoch | Node | Raw Rep | EWMA Rep | Tier | Action |")
    print("|---|---|---|---|---|---|")
    for r in records:
        print(f"| {r['epoch']:5d} | {r['node']:9s} | {r['raw_rep']:.4f}  | {r['ewma_rep']:.4f}   | {r['tier']:7s} | {r['action']:6s} |")
    return records

if __name__ == "__main__":
    test_fixture_assertion()
    run_hermetic_replay()
    run_transient_bad_probes_scenario()
