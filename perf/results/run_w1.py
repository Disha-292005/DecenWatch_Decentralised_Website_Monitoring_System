#!/usr/bin/env python3
"""
perf/results/run_w1.py
Driver for Workload W1 benchmark. Runs each arm in an isolated subprocess.
Measures warm in-process pipeline:
  extract_features_from_report -> calculate_batch_reputation -> EWMA -> tier
N = 20, 50, 100 nodes across 200 epochs (10 repeats x 20 epochs).
"""

import os
import sys
import json
import tempfile
import subprocess
import numpy as np

TEMP_DIR = os.environ.get("TEMP", tempfile.gettempdir())
PHASE0_SRC = os.path.join(TEMP_DIR, "phase0_src")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORKER_PATH = os.path.join(REPO_ROOT, "perf", "results", "w1_worker.py")
VENV_PYTHON = os.path.abspath(os.path.join(REPO_ROOT, "venv", "Scripts", "python.exe"))
if not os.path.exists(VENV_PYTHON):
    VENV_PYTHON = sys.executable

def bootstrap_ci(data, n_resamples=2000, alpha=0.05):
    data = np.asarray(data)
    if len(data) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(42)
    boot_means = [np.mean(rng.choice(data, size=len(data), replace=True)) for _ in range(n_resamples)]
    low = np.percentile(boot_means, 100 * (alpha / 2))
    high = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(np.mean(data)), float(low), float(high)

def run_worker_proc(src_dir: str, cand_flag: bool, n_nodes: int, n_epochs: int = 20, n_repeats: int = 10):
    cmd = [
        VENV_PYTHON,
        WORKER_PATH,
        src_dir,
        str(cand_flag),
        str(n_nodes),
        str(n_epochs),
        str(n_repeats)
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=src_dir)
    if proc.returncode != 0:
        print(f"Worker failed for {src_dir} (cand={cand_flag}, N={n_nodes}):")
        print(proc.stderr)
        raise RuntimeError(f"Worker failed with code {proc.returncode}")
        
    out = proc.stdout
    start_tag = "RESULT_JSON_START"
    end_tag = "RESULT_JSON_END"
    idx1 = out.find(start_tag)
    idx2 = out.find(end_tag)
    if idx1 == -1 or idx2 == -1:
        raise ValueError(f"Could not parse worker output: {out}")
        
    json_str = out[idx1 + len(start_tag):idx2].strip()
    return json.loads(json_str)

def main():
    print("=" * 115)
    print("WORKLOAD W1: IN-PROCESS PIPELINE BENCHMARK (10 repeats x 20 epochs = 200 epochs)")
    print("Arms: B0 (phase0-closed), B1 (perf-fixes, shadow OFF), B2 (perf-fixes, shadow ON)")
    print("=" * 115)
    
    results = {}
    arms = [
        ("B0", PHASE0_SRC, False),
        ("B1", REPO_ROOT, False),
        ("B2", REPO_ROOT, True),
    ]
    
    for arm_name, src_dir, cand_flag in arms:
        results[arm_name] = {}
        for n in [20, 50, 100]:
            print(f"Executing Arm {arm_name} (N={n} nodes)...", flush=True)
            res = run_worker_proc(src_dir, cand_flag, n_nodes=n, n_epochs=20, n_repeats=10)
            results[arm_name][n] = res
            
    out_file = os.path.join(REPO_ROOT, "perf", "results", "w1_results.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nW1 Results saved to {out_file}\n")
    
    print("=" * 125)
    print(f"{'Arm':<5} | {'N':<4} | {'Init (ms)':<10} | {'Median Epoch (ms)':<22} | {'p95 Epoch (ms)':<20} | {'Throughput (rep/s)':<22} | {'Verdict'}")
    print("-" * 125)
    
    for n in [20, 50, 100]:
        b0_res = results["B0"][n]
        b0_med, b0_med_l, b0_med_u = bootstrap_ci(b0_res["epoch_medians"])
        b0_p95, b0_p95_l, b0_p95_u = bootstrap_ci(b0_res["epoch_p95s"])
        b0_thr, _, _ = bootstrap_ci(b0_res["throughputs"])
        cv_b0 = float(np.std(b0_res["epoch_medians"]) / np.mean(b0_res["epoch_medians"]))
        
        print(f"{'B0':<5} | {n:<4} | {b0_res['init_ms']:<10.2f} | {b0_med:.2f} [{b0_med_l:.2f}, {b0_med_u:.2f}]    | {b0_p95:.2f} [{b0_p95_l:.2f}, {b0_p95_u:.2f}]  | {b0_thr:<6.1f} (CV={cv_b0*100:.1f}%)       | BASELINE")
        
        for arm_name in ["B1", "B2"]:
            arm_res = results[arm_name][n]
            arm_med, arm_med_l, arm_med_u = bootstrap_ci(arm_res["epoch_medians"])
            arm_p95, arm_p95_l, arm_p95_u = bootstrap_ci(arm_res["epoch_p95s"])
            arm_thr, _, _ = bootstrap_ci(arm_res["throughputs"])
            
            # Deltas
            deltas_med = np.array(arm_res["epoch_medians"]) - np.array(b0_res["epoch_medians"])
            deltas_p95 = np.array(arm_res["epoch_p95s"]) - np.array(b0_res["epoch_p95s"])
            d_med_m, d_med_l, d_med_u = bootstrap_ci(deltas_med)
            d_p95_m, d_p95_l, d_p95_u = bootstrap_ci(deltas_p95)
            
            noise_floor_ms = cv_b0 * b0_med
            no_increase = (d_med_l <= 0.0 <= d_med_u) or (abs(d_med_m) <= noise_floor_ms)
            verdict = "NO LATENCY INCREASE" if no_increase else "INCREASE DETECTED"
            
            print(f"{arm_name:<5} | {n:<4} | {arm_res['init_ms']:<10.2f} | {arm_med:.2f} [{arm_med_l:.2f}, {arm_med_u:.2f}]    | {arm_p95:.2f} [{arm_p95_l:.2f}, {arm_p95_u:.2f}]  | {arm_thr:<6.1f} (Δ={d_med_m:+.2f}ms)       | {verdict}")
        print("-" * 125)

if __name__ == "__main__":
    main()
