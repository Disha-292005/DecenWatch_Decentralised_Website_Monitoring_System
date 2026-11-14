#!/usr/bin/env python3
"""
perf/results/w1_worker.py
Isolated worker for Workload W1.
Runs in its own process to prevent C-extension reload issues.
"""

import os
import sys
import time
import json
import numpy as np

def run_worker(src_root: str, candidate_loaded: bool, n_nodes: int, n_epochs: int, n_repeats: int):
    sys.path.insert(0, os.path.join(src_root, "node_service", "src"))
    sys.path.insert(0, os.path.join(src_root, "node_service"))
    
    from ml_consensus_engine import MLConsensusEngine
    
    # Measure init time
    init_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        eng = MLConsensusEngine(node_id="benchmark_node")
        init_times.append((time.perf_counter() - t0) * 1000.0)
    median_init_ms = float(np.median(init_times))
    
    engine = MLConsensusEngine(node_id="benchmark_node")
    engine.state_file = None
    engine.save_state = lambda: None
    engine.load_state = lambda: None
    engine.load_monitoring_history = lambda: None
    engine.ewma_reputations = {}
    engine.reputation = {}
    engine.reputation_history = {"benchmark_node": []}
    engine.node_latencies = {}
    engine.node_failures = {}
    if hasattr(engine, "candidate_loaded"):
        engine.candidate_loaded = candidate_loaded
        
    urls = [f"https://service.org/endpoint_{k}" for k in range(10)]
    node_ids = [f"node_{i}" for i in range(n_nodes)]
    
    rng = np.random.RandomState(42)
    def make_reports(epoch):
        reps = []
        for nid in node_ids:
            for u in urls:
                reps.append({
                    "url": u,
                    "epoch_id": epoch,
                    "response_ms": float(rng.lognormal(mean=5.5, sigma=0.3)),
                    "status_code": 200,
                    "ssl_valid": True,
                    "content_hash": "hash_val",
                    "is_reachable": True,
                    "node_address": nid,
                    "node_id": nid,
                    "timestamp": 1000.0 + epoch * 60.0
                })
        return reps

    # Discard warm-up (5 epochs)
    for w in range(5):
        epoch_reps = make_reports(w)
        feats = []
        for r in epoch_reps:
            f = engine.extract_features_from_report(r)
        for nid in node_ids:
            f = engine.get_node_features(nid) if hasattr(engine, "get_node_features") else f
            if f:
                feats.append(f)
        if hasattr(engine, "calculate_batch_reputation"):
            raws = engine.calculate_batch_reputation(feats)
            for i, nid in enumerate(node_ids):
                ewma = engine.apply_ewma_smoothing(nid, float(raws[i]))
                engine.apply_mitigation_policy(ewma, nid)

    # 10 repeats
    repeat_epoch_medians = []
    repeat_epoch_p95s = []
    repeat_throughputs = []
    
    for rep in range(n_repeats):
        epoch_times_ms = []
        for epoch in range(1, n_epochs + 1):
            epoch_reps = make_reports(epoch)
            t_start = time.perf_counter()
            
            # Feature extraction
            feats = []
            for r in epoch_reps:
                f = engine.extract_features_from_report(r)
            for nid in node_ids:
                f = engine.get_node_features(nid) if hasattr(engine, "get_node_features") else f
                if f:
                    feats.append(f)
                    
            raws = engine.calculate_batch_reputation(feats)
            for i, nid in enumerate(node_ids):
                ewma = engine.apply_ewma_smoothing(nid, float(raws[i]))
                engine.apply_mitigation_policy(ewma, nid)
                
            t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            epoch_times_ms.append(t_elapsed_ms)
            
        med_ms = float(np.median(epoch_times_ms))
        p95_ms = float(np.percentile(epoch_times_ms, 95))
        throughput = (n_nodes * len(urls)) / (med_ms / 1000.0)
        
        repeat_epoch_medians.append(med_ms)
        repeat_epoch_p95s.append(p95_ms)
        repeat_throughputs.append(throughput)
        
    return {
        "n_nodes": n_nodes,
        "init_ms": median_init_ms,
        "epoch_medians": repeat_epoch_medians,
        "epoch_p95s": repeat_epoch_p95s,
        "throughputs": repeat_throughputs,
    }

if __name__ == "__main__":
    src_root = sys.argv[1]
    candidate_loaded = (sys.argv[2].lower() == "true")
    n_nodes = int(sys.argv[3])
    n_epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    n_repeats = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    
    res = run_worker(src_root, candidate_loaded, n_nodes, n_epochs, n_repeats)
    print("RESULT_JSON_START")
    print(json.dumps(res))
    print("RESULT_JSON_END")

