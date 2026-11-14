"""
Experiment E4 - All-Down Byzantine Attack Benchmark
Evaluates Baselines under lie_type="down" (100% of malicious reports claim live targets are DOWN)
across flaky noise levels 0%, 15%, 25%, scales N in {10, 20, 50}, malicious ratios 10-40%, 5 seeds.
"""

import sys
import os
import time
import argparse
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

# Add repo root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from node_service.src.ml_consensus_engine import MLConsensusEngine
from scripts.exp_e4_baselines import (
    AttackReportGenerator,
    TARGET_URLS,
    run_centralized_sim,
    run_naive_majority_sim,
    run_round_robin_sim,
    run_decenwatch_sim
)

OUT_CSV = "results/e4_all_down_runs.csv"
SUM_CSV = "results/e4_all_down_summary.csv"


def run_all_down_matrix(smoke: bool = False):
    if smoke:
        seeds = [42]
        scales = [10]
        malicious_ratios = [0.20, 0.40]
        flaky_dropouts = [0.0, 0.25]
        n_epochs = 5
    else:
        seeds = [42, 43, 44, 45, 46]
        scales = [10, 20, 50]
        malicious_ratios = [0.10, 0.20, 0.30, 0.40]
        flaky_dropouts = [0.0, 0.15, 0.25]
        n_epochs = 15

    baselines = ["centralized", "naive_majority", "round_robin", "decenwatch"]
    total_configs = len(seeds) * len(scales) * len(malicious_ratios) * len(flaky_dropouts) * len(baselines)

    print(f"=== Experiment E4: All-Down Attack Benchmark ===", flush=True)
    print(f"Total parameter combinations: {total_configs} runs", flush=True)
    print(f"Lie Type: 'down' (every attacker votes DOWN) | Epochs: {n_epochs}", flush=True)
    print(f"Seeds: {seeds} | Scales: {scales} | Ratios: {malicious_ratios} | Flaky: {flaky_dropouts}\n", flush=True)

    records = []
    run_idx = 0
    t0_all = time.time()

    for sd in seeds:
        for n_nodes in scales:
            for mal_ratio in malicious_ratios:
                for flk in flaky_dropouts:
                    n_malicious = max(1, int(round(n_nodes * mal_ratio)))
                    node_roles = {f"node_{i}": (i < n_malicious) for i in range(n_nodes)}

                    for b_name in baselines:
                        run_idx += 1
                        t_start = time.time()

                        # Independent fresh generator with identical seed per baseline for perfect pairing
                        generator = AttackReportGenerator(
                            attack_type="blatant",
                            lie_type="down",
                            wake_epoch=1,
                            flaky_dropout=flk,
                            seed=sd
                        )

                        if b_name == "centralized":
                            kill_epoch = max(2, (n_epochs // 2) + 1)
                            res = run_centralized_sim(generator, n_epochs=n_epochs, kill_epoch=kill_epoch)
                        elif b_name == "naive_majority":
                            res = run_naive_majority_sim(generator, node_roles, n_epochs=n_epochs)
                        elif b_name == "round_robin":
                            res = run_round_robin_sim(generator, node_roles, n_epochs=n_epochs, n_shards=2)
                        elif b_name == "decenwatch":
                            res = run_decenwatch_sim(generator, node_roles, n_epochs=n_epochs)

                        dt = time.time() - t_start

                        records.append({
                            "baseline": b_name,
                            "seed": sd,
                            "n_nodes": n_nodes,
                            "attack_type": "blatant",
                            "lie_type": "down",
                            "malicious_ratio": mal_ratio,
                            "flaky_dropout": flk,
                            "n_epochs": n_epochs,
                            "consensus_accuracy": res["consensus_accuracy"],
                            "consensus_error_pct": res["consensus_error_pct"],
                            "pre_crash_accuracy": res["pre_crash_accuracy"],
                            "attacker_containment_rate": res["attacker_containment_rate"],
                            "hfqr": res["hfqr"],
                            "detection_delay_epochs": res["detection_delay_epochs"],
                            "spof_failure_observed": res["spof_failure_observed"],
                            "runtime_s": round(dt, 3),
                            "notes": res["notes"]
                        })

                        if run_idx % 20 == 0 or run_idx == total_configs:
                            print(f"[{run_idx:03d}/{total_configs:03d}] Baseline={b_name:14s} | N={n_nodes:2d} | "
                                  f"Mal={mal_ratio:.2f} | Flk={flk:.2f} | Acc={res['consensus_accuracy']*100:5.1f}% | "
                                  f"Contain={res['attacker_containment_rate']*100:5.1f}% | Delay={res['detection_delay_epochs']} | "
                                  f"Time={dt:.2f}s", flush=True)

    elapsed_all = time.time() - t0_all
    print(f"\nMatrix execution completed in {elapsed_all:.2f} s.", flush=True)

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved granular runs to {OUT_CSV} ({len(df)} rows).", flush=True)

    summary_df = df.groupby(["baseline", "malicious_ratio", "n_nodes", "flaky_dropout"]).agg({
        "consensus_accuracy": ["mean", "std"],
        "consensus_error_pct": ["mean", "std"],
        "pre_crash_accuracy": ["mean", "std"],
        "attacker_containment_rate": ["mean", "std"],
        "hfqr": ["mean", "std"],
        "detection_delay_epochs": ["mean", "std"],
        "runtime_s": ["mean"]
    }).reset_index()

    summary_df.columns = ["_".join(c).strip("_") if c[1] else c[0] for c in summary_df.columns.values]
    summary_df.to_csv(SUM_CSV, index=False)
    print(f"Saved summary to {SUM_CSV} ({len(summary_df)} rows).\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment E4 All-Down Benchmark")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test")
    args = parser.parse_args()
    run_all_down_matrix(smoke=args.smoke)

