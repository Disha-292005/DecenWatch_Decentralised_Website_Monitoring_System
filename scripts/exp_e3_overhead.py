#!/usr/bin/env python3
"""
scripts/exp_e3_overhead.py
--------------------------
Experiment E3: Empirical Blockchain and Consensus Overhead Measurement.
Measures gas per function, confirmation latency, analytical gossip message count,
and process CPU/memory overhead for N in {10, 20, 50} across 10 epochs.

Outputs: results/e3_overhead.csv
Columns: n_nodes, epoch, function, gas, local_evm_latency_ms, gossip_msgs_analytical, cpu_pct, mem_mb
"""

import os
import sys
import json
import time
import argparse
import threading
import subprocess
import psutil
import pandas as pd

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUTPUT_CSV = os.path.join(RESULTS_DIR, "e3_overhead.csv")
BLOCKCHAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "blockchain"))
BENCHMARK_SCRIPT = "scripts/run_e3_benchmark.cjs"
TARGET_URL_COUNT = 10  # Analytical W parameter (targets per epoch)


class SubprocessMetricsSampler(threading.Thread):
    """Samples real RSS memory (MB) and CPU% via psutil for a subprocess tree."""

    def __init__(self, pid: int, sample_interval: float = 0.02):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = sample_interval
        self.running = True
        self._last_times = {}
        self._last_t = time.time()
        self.current_window_cpu = []
        self.current_window_mem = []
        self.lock = threading.Lock()

    def run(self):
        try:
            parent = psutil.Process(self.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return

        while self.running:
            try:
                now = time.time()
                dt = now - self._last_t
                children = parent.children(recursive=True)
                procs = [parent] + children

                total_rss = sum(p.memory_info().rss for p in procs) / (1024 * 1024)

                curr_times = {}
                for p in procs:
                    try:
                        ct = p.cpu_times()
                        curr_times[p.pid] = ct.user + ct.system
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

                if dt > 0 and self._last_times:
                    cpu_delta = sum(curr_times[pid] - self._last_times[pid] for pid in curr_times if pid in self._last_times)
                    cpu_pct = (cpu_delta / dt) * 100.0
                else:
                    cpu_pct = 0.0

                self._last_times = curr_times
                self._last_t = now
                with self.lock:
                    self.current_window_cpu.append(cpu_pct)
                    self.current_window_mem.append(total_rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            time.sleep(self.interval)

    def get_window_metrics(self):
        with self.lock:
            if not self.current_window_mem:
                return 0.0, 0.0
            avg_cpu = round(sum(self.current_window_cpu) / len(self.current_window_cpu), 1)
            curr_mem = round(self.current_window_mem[-1], 1)
            self.current_window_cpu.clear()
            self.current_window_mem.clear()
            return avg_cpu, curr_mem

    def stop(self):
        self.running = False


def run_e3_for_nodes(n_nodes: int, n_epochs: int) -> list:
    """Executes the Hardhat EVM benchmark and gathers per-transaction psutil samples."""
    env = os.environ.copy()
    env["E3_NODES"] = str(n_nodes)
    env["E3_EPOCHS"] = str(n_epochs)

    cmd = ["npx.cmd", "hardhat", "run", BENCHMARK_SCRIPT] if os.name == "nt" else ["npx", "hardhat", "run", BENCHMARK_SCRIPT]

    p = subprocess.Popen(
        cmd,
        cwd=BLOCKCHAIN_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    sampler = SubprocessMetricsSampler(p.pid, sample_interval=0.02)
    sampler.start()

    records = []
    gossip_analytical = n_nodes * (n_nodes - 1) * TARGET_URL_COUNT

    for line in p.stdout:
        line = line.strip()
        if line.startswith("RECORD:"):
            json_str = line[len("RECORD:"):].strip()
            data = json.loads(json_str)
            # Sample live metrics for this epoch/transaction
            cpu_val, mem_val = sampler.get_window_metrics()
            records.append({
                "n_nodes": data["n_nodes"],
                "epoch": data["epoch"],
                "function": data["function"],
                "gas": data["gas"],
                "local_evm_latency_ms": data["local_evm_latency_ms"],
                "gossip_msgs_analytical": gossip_analytical,
                "cpu_pct": cpu_val,
                "mem_mb": mem_val
            })

    stdout_rest, stderr_data = p.communicate()
    sampler.stop()

    if p.returncode != 0:
        raise RuntimeError(f"Hardhat benchmark failed with code {p.returncode}:\n{stderr_data}")

    return records


def main():
    parser = argparse.ArgumentParser(description="Experiment E3: Blockchain & Consensus Overhead")
    parser.add_argument("--smoke", action="store_true", help="Run quick verification smoke test (N=10, 2 epochs)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.smoke:
        print("[E3 SMOKE] Running quick verification run (N=10, 2 epochs)...")
        start_t = time.time()
        records = run_e3_for_nodes(n_nodes=10, n_epochs=2)
        elapsed = time.time() - start_t

        df_smoke = pd.DataFrame(records)
        df_smoke.to_csv(OUTPUT_CSV, index=False)

        print("\n--- E3 Smoke Test Output (Saved to results/e3_overhead.csv) ---")
        print(df_smoke.to_string(index=False))
        print(f"\nWall-clock elapsed: {elapsed:.2f} seconds")

        projected_s = elapsed * (10 + 20 + 50) / 10.0
        print(f"Projected full run execution time (N=10, 20, 50 across 10 epochs): ~{projected_s:.1f} seconds")
        return

    # FULL EXPERIMENT
    print("[E3 FULL] Running full empirical overhead benchmark (N in {10, 20, 50}, 10 epochs each)...")
    all_records = []
    total_start = time.time()

    for n_nodes in [10, 20, 50]:
        print(f"--> Benchmarking N={n_nodes} across 10 epochs...")
        n_start = time.time()
        records = run_e3_for_nodes(n_nodes=n_nodes, n_epochs=10)
        all_records.extend(records)
        print(f"    Completed N={n_nodes} in {time.time() - n_start:.2f}s ({len(records)} transactions recorded)")

    total_elapsed = time.time() - total_start
    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n[E3 FULL COMPLETE] Saved {len(df)} records to {OUTPUT_CSV}")
    print(f"Total wall-clock elapsed: {total_elapsed:.2f} seconds")

    # Display 3 sample rows with varying CPU and Mem values as proof
    print("\n--- Proof of Real Process Sampling (3 consecutive records with varying cpu_pct and mem_mb) ---")
    proof_rows = df.iloc[1:4][["n_nodes", "epoch", "function", "gas", "local_evm_latency_ms", "cpu_pct", "mem_mb"]]
    print(proof_rows.to_string(index=False))

    # Mean and SD per (n_nodes, function)
    print("\n--- Summary Statistics: Mean and SD per (n_nodes, function) ---")
    summary = df.groupby(["n_nodes", "function"]).agg(
        gas_mean=("gas", "mean"),
        gas_std=("gas", "std"),
        latency_mean=("local_evm_latency_ms", "mean"),
        latency_std=("local_evm_latency_ms", "std"),
        cpu_mean=("cpu_pct", "mean"),
        cpu_std=("cpu_pct", "std"),
        mem_mean=("mem_mb", "mean"),
        mem_std=("mem_mb", "std")
    ).round(2)
    print(summary.to_string())


if __name__ == "__main__":
    main()
