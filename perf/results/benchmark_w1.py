#!/usr/bin/env python3
"""
perf/results/benchmark_w1.py
Workload W1: In-process engine pipeline
(extract_features_from_report -> calculate_batch_reputation -> EWMA -> tier)
N = 20, 50, 100 nodes, 200 epochs, >= 10 repeats.
Arms:
  B0: phase0-closed code in $env:TEMP\phase0_src
  B1: current branch (perf-fixes), shadow mode OFF
  B2: current branch (perf-fixes), shadow mode ON
  B3: live learned policy -> DOES NOT EXIST
"""

import os
import sys
import time
import json
import tempfile
import numpy as np

TEMP_DIR = os.environ.get("TEMP", tempfile.gettempdir())
PHASE0_SRC = os.path.join(TEMP_DIR, "phase0_src")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def bootstrap_ci(data, n_resamples=2000, alpha=0.05):
    data = np.asarray(data)
    if len(data) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(42)
    boot_means = [np.mean(rng.choice(data, size=len(data), replace=True)) for _ in range(n_resamples)]
    low = np.percentile(boot_means, 100 * (alpha / 2))
    high = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(np.mean(data)), float(low), float(high)

def run_in_process_benchmark(src_root: str, candidate_loaded: bool, n_nodes: int, n_epochs: int = 200, n_repeats: int = 10):
    # Dynamically load from specified src_root
    old_sys_path = list(sys.path)
    old_modules = dict(sys.modules)
    
    # Clear out loaded modules to prevent cross-contamination
    for mod in list(sys.modules.keys()):
        if mod.startswith("ml_consensus_engine") or mod.startswith("node_service") or mod.startswith("monitoring_report"):
            del sys.modules[mod]
            
    sys.path.insert(0, os.path.join(src_root, "node_service", "src"))
    sys.path.insert(0, os.path.join(src_root, "node_service"))
    
    import ml_consensus_engine
    EngineClass = ml_consensus_engine.MLConsensusEngine
    
    # Measure init time
    init_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        eng = EngineClass(node_id="benchmark_node")
        init_times.append((time.perf_counter() - t0) * 1000.0)
    mean_init_ms = float(np.median(init_times))
    
    # Setup test engine
    engine = EngineClass(node_id="benchmark_node")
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
    
    # Synthetic telemetry generator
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

    # Run 10 repeats
    repeat_epoch_medians = []
    repeat_epoch_p95s = []
    repeat_throughputs = []
    
    for rep in range(n_repeats):
        epoch_times_ms = []
        for epoch in range(1, n_epochs + 1):
            epoch_reps = make_reports(epoch)
            t_start = time.perf_counter()
            
            # 1. Feature extraction
            feats = []
            for r in epoch_reps:
                f = engine.extract_features_from_report(r)
            for nid in node_ids:
                f = engine.get_node_features(nid) if hasattr(engine, "get_node_features") else f
                if f:
                    feats.append(f)
            
            # 2. Reputation calculation
            raws = engine.calculate_batch_reputation(feats)
            
            # 3. EWMA + mitigation
            for i, nid in enumerate(node_ids):
                ewma = engine.apply_ewma_smoothing(nid, float(raws[i]))
                engine.apply_mitigation_policy(ewma, nid)
                
            t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            epoch_times_ms.append(t_elapsed_ms)
            
        med_ms = float(np.median(epoch_times_ms))
        p95_ms = float(np.percentile(epoch_times_ms, 95))
        # Total reports = n_nodes * len(urls) = n_nodes * 10
        throughput = (n_nodes * len(urls)) / (med_ms / 1000.0)
        
        repeat_epoch_medians.append(med_ms)
        repeat_epoch_p95s.append(p95_ms)
        repeat_throughputs.append(throughput)
        
    # Cleanup sys.path & modules
    sys.path = old_sys_path
    sys.modules.clear()
    sys.modules.update(old_modules)
    
    return {
        "n_nodes": n_nodes,
        "init_ms": mean_init_ms,
        "epoch_medians": repeat_epoch_medians,
        "epoch_p95s": repeat_epoch_p95s,
        "throughputs": repeat_throughputs,
    }

def main():
    print("=" * 80)
    print("WORKLOAD W1: IN-PROCESS PIPELINE BENCHMARK (10 repeats x 200 epochs)")
    print("=" * 80)
    
    results = {}
    arms = [
        ("B0", PHASE0_SRC, False),
        ("B1", REPO_ROOT, False),
        ("B2", REPO_ROOT, True),
    ]
    
    for arm_name, src_dir, cand_flag in arms:
        results[arm_name] = {}
        for n in [20, 50, 100]:
            print(f"Running Arm {arm_name} with N={n} nodes...")
            res = run_in_process_benchmark(src_dir, cand_flag, n_nodes=n, n_epochs=200, n_repeats=10)
            results[arm_name][n] = res
            
    out_file = os.path.join(REPO_ROOT, "perf", "results", "w1_results.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nW1 Results saved to {out_file}")
    
    # Print comparison table
    print("\n" + "=" * 105)
    print(f"{'Arm':<5} | {'N':<4} | {'Init (ms)':<10} | {'Median Epoch (ms)':<20} | {'p95 Epoch (ms)':<18} | {'Throughput (rep/s)':<20} | {'Verdict'}")
    print("-" * 105)
    
    for n in [20, 50, 100]:
        b0_res = results["B0"][n]
        b0_med, b0_med_l, b0_med_u = bootstrap_ci(b0_res["epoch_medians"])
        b0_p95, b0_p95_l, b0_p95_u = bootstrap_ci(b0_res["epoch_p95s"])
        b0_thr, _, _ = bootstrap_ci(b0_res["throughputs"])
        cv_b0 = float(np.std(b0_res["epoch_medians"]) / np.mean(b0_res["epoch_medians"]))
        
        print(f"{'B0':<5} | {n:<4} | {b0_res['init_ms']:<10.2f} | {b0_med:.2f} [{b0_med_l:.2f}, {b0_med_u:.2f}]  | {b0_p95:.2f} [{b0_p95_l:.2f}, {b0_p95_u:.2f}] | {b0_thr:.1f} (CV={cv_b0*100:.1f}%) | BASELINE")
        
        for arm_name in ["B1", "B2"]:
            arm_res = results[arm_name][n]
            arm_med, arm_med_l, arm_med_u = bootstrap_ci(arm_res["epoch_medians"])
            arm_p95, arm_p95_l, arm_p95_u = bootstrap_ci(arm_res["epoch_p95s"])
            arm_thr, _, _ = bootstrap_ci(arm_res["throughputs"])
            
            # Delta CI
            deltas_med = np.array(arm_res["epoch_medians"]) - np.array(b0_res["epoch_medians"])
            deltas_p95 = np.array(arm_res["epoch_p95s"]) - np.array(b0_res["epoch_p95s"])
            d_med_m, d_med_l, d_med_u = bootstrap_ci(deltas_med)
            d_p95_m, d_p95_l, d_p95_u = bootstrap_ci(deltas_p95)
            
            # Check condition: CI contains 0 or inside noise floor
            # Noise floor = cv_b0 * b0_med
            noise_floor_ms = cv_b0 * b0_med
            no_increase = (d_med_l <= 0.0 <= d_med_u) or (abs(d_med_m) <= noise_floor_ms)
            verdict = "NO LATENCY INCREASE" if no_increase else "INCREASE DETECTED"
            
            print(f"{arm_name:<5} | {n:<4} | {arm_res['init_ms']:<10.2f} | {arm_med:.2f} [{arm_med_l:.2f}, {arm_med_u:.2f}]  | {arm_p95:.2f} [{arm_p95_l:.2f}, {arm_p95_u:.2f}] | {arm_thr:.1f} (Δ={d_med_m:+.2f}ms) | {verdict}")
        print("-" * 105)

if __name__ == "__main__":
    main()

