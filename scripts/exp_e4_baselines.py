#!/usr/bin/env python3
"""
scripts/exp_e4_baselines.py
===========================
Experiment E4 (R1.2, R2.5): Baseline Architecture Comparison Benchmark for DecenWatch.
Evaluates consensus accuracy, Byzantine attacker containment, detection delay, and HFQR across:
  1. Centralized: Single monitor server; subjected to mid-run crash (at epoch = floor(T/2) + 1)
     serving as a crash-availability demonstration (proving unrecoverable SPOF).
     Also records pre-crash monitoring accuracy.
  2. Naive Decentralized: Unweighted majority voting across all N nodes without ML scoring,
     reputation tracking, or quarantine filtering.
  3. Static Round-Robin Sharding: Fixed partition of nodes into static shards (K shards)
     with static URL assignments; no dynamic reputation rebalancing.
  4. Full DecenWatch: Proposed framework with ML pipeline (RF + IF + Meta-Learner),
     EWMA reputation tracking (alpha=0.3), 4-tier filtering, and quarantine exclusion (<0.38).

Operating points:
  - Network scales: N in {10, 20, 50}
  - Attack types: blatant (mixed lies) and subtle (3-10% latency/error injection)
  - Malicious ratios: 10%, 20%, 30%, 40%
  - Flaky-honest dropouts: 0.0, 0.15
  - Seeds: 42 to 46 (5 seeds)
  - Epochs: 15 per run (smoke: 5 epochs, N=10, 1 seed, 2 ratios)
  - Total full runs: 4 baselines * 5 seeds * 3 scales * 2 attacks * 4 ratios * 2 flaky = 960 runs.

Outputs:
  - results/e4_baseline_comparison.csv: Full 960-run record
  - results/e4_summary.csv: Grouped mean +- SD over 5 seeds
"""

import os
import sys
import time
import argparse
import random
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

# Suppress verbose warnings and logs
logging.getLogger().setLevel(logging.ERROR)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.extend([ROOT, os.path.join(ROOT, "node_service")])

from src.ml_consensus_engine import MLConsensusEngine
from scripts.exp_e1_attack_matrix import AttackReportGenerator, TARGET_URLS

RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUTPUT_CSV = os.path.join(RESULTS_DIR, "e4_baseline_comparison.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "e4_summary.csv")


def run_centralized_sim(
    generator: AttackReportGenerator,
    n_epochs: int,
    kill_epoch: int
) -> Dict:
    """
    Baseline 1: Centralized Single Monitor (Crash-Availability Demonstration).
    A single monitoring node (node_0, honest) observes targets.
    At epoch kill_epoch, it crashes (SPOF) and ceases all telemetry.
    Pre-crash accuracy is measured during epochs 1 .. kill_epoch - 1.
    """
    total_rounds = 0
    correct_rounds = 0
    pre_crash_rounds = 0
    pre_crash_correct = 0
    spof_observed = False

    for epoch in range(1, n_epochs + 1):
        if epoch >= kill_epoch:
            spof_observed = True
            for url in TARGET_URLS:
                total_rounds += 1
                # System is down -> fails ground truth (UP)
        else:
            for url in TARGET_URLS:
                total_rounds += 1
                pre_crash_rounds += 1
                rep, _ = generator.generate_report(node_id="central_monitor", is_malicious=False, url=url, epoch=epoch)
                if rep.get("is_reachable", False) and rep.get("status") == "success":
                    correct_rounds += 1
                    pre_crash_correct += 1

    consensus_acc = (correct_rounds / total_rounds) if total_rounds > 0 else 0.0
    pre_acc = (pre_crash_correct / pre_crash_rounds) if pre_crash_rounds > 0 else 0.0

    return {
        "consensus_accuracy": round(consensus_acc, 4),
        "consensus_error_pct": round((1.0 - consensus_acc) * 100.0, 2),
        "pre_crash_accuracy": round(pre_acc, 4),
        "attacker_containment_rate": 0.0,
        "hfqr": 0.0,
        "detection_delay_epochs": np.nan,
        "spof_failure_observed": spof_observed,
        "notes": f"Crash-availability demo (crashed at epoch {kill_epoch})"
    }


def run_naive_majority_sim(
    generator: AttackReportGenerator,
    node_roles: Dict[str, bool],
    n_epochs: int
) -> Dict:
    """
    Baseline 2: Naive Decentralized Majority Voting.
    All N nodes vote with equal weight. No ML, no reputation, no quarantine.
    """
    total_rounds = 0
    correct_rounds = 0

    for epoch in range(1, n_epochs + 1):
        reports_by_url = {url: [] for url in TARGET_URLS}
        for nid, is_mal in node_roles.items():
            for url in TARGET_URLS:
                rep, _ = generator.generate_report(nid, is_mal, url, epoch)
                reports_by_url[url].append(rep)

        for url, u_reps in reports_by_url.items():
            total_rounds += 1
            votes_up = sum(1 for r in u_reps if r.get("is_reachable", False) and r.get("status") == "success")
            consensus_up = (votes_up > len(u_reps) / 2)
            if consensus_up:
                correct_rounds += 1

    consensus_acc = (correct_rounds / total_rounds) if total_rounds > 0 else 0.0
    return {
        "consensus_accuracy": round(consensus_acc, 4),
        "consensus_error_pct": round((1.0 - consensus_acc) * 100.0, 2),
        "pre_crash_accuracy": round(consensus_acc, 4),
        "attacker_containment_rate": 0.0,
        "hfqr": 0.0,
        "detection_delay_epochs": np.nan,
        "spof_failure_observed": False,
        "notes": "Unweighted majority; no containment"
    }


def run_round_robin_sim(
    generator: AttackReportGenerator,
    node_roles: Dict[str, bool],
    n_epochs: int,
    n_shards: int = 2
) -> Dict:
    """
    Baseline 3: Static Round-Robin Sharding.
    Nodes are statically partitioned into shards; each shard handles a subset of URLs.
    No dynamic re-sharding or reputation filtering.
    """
    nodes = list(node_roles.keys())
    shard_size = max(1, len(nodes) // n_shards)
    shards = [nodes[i * shard_size : (i + 1) * shard_size] for i in range(n_shards)]
    if len(nodes) % n_shards != 0:
        shards[-1].extend(nodes[n_shards * shard_size :])

    urls_per_shard = len(TARGET_URLS) // n_shards
    total_rounds = 0
    correct_rounds = 0

    for epoch in range(1, n_epochs + 1):
        for s_idx, shard_nodes in enumerate(shards):
            shard_urls = TARGET_URLS[s_idx * urls_per_shard : (s_idx + 1) * urls_per_shard]
            if s_idx == n_shards - 1:
                shard_urls = TARGET_URLS[s_idx * urls_per_shard :]

            for url in shard_urls:
                total_rounds += 1
                shard_reports = []
                for nid in shard_nodes:
                    is_mal = node_roles[nid]
                    rep, _ = generator.generate_report(nid, is_mal, url, epoch)
                    shard_reports.append(rep)

                votes_up = sum(1 for r in shard_reports if r.get("is_reachable", False) and r.get("status") == "success")
                consensus_up = (votes_up > len(shard_reports) / 2)
                if consensus_up:
                    correct_rounds += 1

    consensus_acc = (correct_rounds / total_rounds) if total_rounds > 0 else 0.0
    return {
        "consensus_accuracy": round(consensus_acc, 4),
        "consensus_error_pct": round((1.0 - consensus_acc) * 100.0, 2),
        "pre_crash_accuracy": round(consensus_acc, 4),
        "attacker_containment_rate": 0.0,
        "hfqr": 0.0,
        "detection_delay_epochs": np.nan,
        "spof_failure_observed": False,
        "notes": f"Static {n_shards}-shard partition; no reputation rebalancing"
    }


def run_decenwatch_sim(
    generator: AttackReportGenerator,
    node_roles: Dict[str, bool],
    n_epochs: int
) -> Dict:
    """
    Baseline 4: Full DecenWatch Architecture.
    Production ML Consensus Engine with EWMA reputation, 4-tier filtering,
    and quarantine exclusion (<0.38).
    """
    engine = MLConsensusEngine(node_id="consensus_leader", alpha=0.3)
    if hasattr(engine.rf_model, "n_jobs"):
        engine.rf_model.n_jobs = 1
    if hasattr(engine.iso_model, "n_jobs"):
        engine.iso_model.n_jobs = 1

    node_ewma = {nid: 0.95 for nid in node_roles}
    ever_quarantined = {nid: False for nid in node_roles}
    detected = False
    detection_delay = np.nan

    total_rounds = 0
    correct_rounds = 0

    for epoch in range(1, n_epochs + 1):
        all_reports = []
        reports_by_url = {url: [] for url in TARGET_URLS}

        for nid, is_mal in node_roles.items():
            for url in TARGET_URLS:
                rep, _ = generator.generate_report(nid, is_mal, url, epoch)
                all_reports.append(rep)
                reports_by_url[url].append(rep)

        # 1. Consensus Voting excluding Quarantined Nodes (<0.38)
        majority_verdicts = {}
        for url, u_reps in reports_by_url.items():
            total_rounds += 1
            active_reps = [r for r in u_reps if node_ewma[r["node_id"]] >= 0.38]
            if not active_reps:
                active_reps = u_reps

            votes_up = sum(1 for r in active_reps if r.get("is_reachable", False) and r.get("status") == "success")
            consensus_up = (votes_up > len(active_reps) / 2)
            majority_verdicts[url] = consensus_up
            if consensus_up:
                correct_rounds += 1

        # 2. Production ML Feature Extraction
        features_list = []
        for rep in all_reports:
            feat = engine.extract_features_from_report(rep, majority_verdicts=majority_verdicts)
            feat["node_id"] = rep["node_id"]
            features_list.append(feat)

        # 3. Production Batch Reputation Inference
        raw_scores = engine.calculate_batch_reputation(features_list)

        node_scores = {nid: [] for nid in node_roles}
        for i, feat in enumerate(features_list):
            nid = feat.get("node_id")
            if nid in node_scores and i < len(raw_scores):
                node_scores[nid].append(float(raw_scores[i]))

        # 4. EWMA Update and Quarantine Tagging
        for nid, scores in node_scores.items():
            avg_score = float(np.mean(scores)) if scores else 0.5
            node_ewma[nid] = 0.3 * avg_score + 0.7 * node_ewma[nid]
            if node_ewma[nid] < 0.38:
                ever_quarantined[nid] = True

        malicious_quarantined = any(ever_quarantined[nid] for nid, is_m in node_roles.items() if is_m)
        if malicious_quarantined and not detected:
            detected = True
            detection_delay = float(epoch)

    n_mal = sum(1 for is_m in node_roles.values() if is_m)
    n_hon = len(node_roles) - n_mal

    tp = sum(1 for nid, is_m in node_roles.items() if is_m and ever_quarantined[nid])
    fp = sum(1 for nid, is_m in node_roles.items() if not is_m and ever_quarantined[nid])

    containment_rate = (tp / n_mal) if n_mal > 0 else 0.0
    hfqr = (fp / n_hon) if n_hon > 0 else 0.0
    consensus_acc = (correct_rounds / total_rounds) if total_rounds > 0 else 0.0

    return {
        "consensus_accuracy": round(consensus_acc, 4),
        "consensus_error_pct": round((1.0 - consensus_acc) * 100.0, 2),
        "pre_crash_accuracy": round(consensus_acc, 4),
        "attacker_containment_rate": round(containment_rate, 4),
        "hfqr": round(hfqr, 4),
        "detection_delay_epochs": (detection_delay if detected else np.nan),
        "spof_failure_observed": False,
        "notes": "Full ML EWMA + 4-tier filtering"
    }


def run_experiment(smoke: bool = False):
    print("=" * 85, flush=True)
    print(f"EXPERIMENT E4: Baseline Architecture Comparison Benchmark {'[SMOKE RUN]' if smoke else '[FULL RUN]'}", flush=True)
    print("Baselines: (1) Centralized (Crash Demo), (2) Naive Majority, (3) Static Round-Robin, (4) DecenWatch", flush=True)
    print("=" * 85, flush=True)

    if smoke:
        seeds = [42]
        scales = [10]
        attack_types = ["blatant", "subtle"]
        malicious_ratios = [0.20, 0.40]
        flaky_dropouts = [0.0, 0.15]
        n_epochs = 5
    else:
        seeds = [42, 43, 44, 45, 46]
        scales = [10, 20, 50]
        attack_types = ["blatant", "subtle"]
        malicious_ratios = [0.10, 0.20, 0.30, 0.40]
        flaky_dropouts = [0.0, 0.15]
        n_epochs = 15

    baselines = ["centralized", "naive_majority", "round_robin", "decenwatch"]
    total_configs = len(seeds) * len(scales) * len(attack_types) * len(malicious_ratios) * len(flaky_dropouts) * len(baselines)

    print(f"Total parameter combinations: {total_configs} runs", flush=True)
    print(f"Epochs per run: {n_epochs} | Monitored URLs: {len(TARGET_URLS)}\n", flush=True)

    records = []
    run_idx = 0
    t0_all = time.time()

    for sd in seeds:
        for n_nodes in scales:
            for atk in attack_types:
                for mal_ratio in malicious_ratios:
                    for flk in flaky_dropouts:
                        generator = AttackReportGenerator(
                            attack_type=atk,
                            lie_type="mixed",
                            wake_epoch=1,
                            flaky_dropout=flk,
                            seed=sd
                        )

                        n_malicious = max(1, int(round(n_nodes * mal_ratio)))
                        node_roles = {f"node_{i}": (i < n_malicious) for i in range(n_nodes)}

                        for b_name in baselines:
                            run_idx += 1
                            t_start = time.time()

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

                            rec = {
                                "baseline": b_name,
                                "seed": sd,
                                "n_nodes": n_nodes,
                                "attack_type": atk,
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
                            }
                            records.append(rec)

                            if smoke or run_idx % 50 == 0 or run_idx == total_configs:
                                delay_str = f"{res['detection_delay_epochs']:.1f}" if not np.isnan(res['detection_delay_epochs']) else "N/A"
                                print(f"[{run_idx:03d}/{total_configs:03d}] {b_name:15s} | N={n_nodes:2d} | Atk={atk:7s} | Mal={mal_ratio:.2f} | Flk={flk:.2f} | "
                                      f"ConsAcc={res['consensus_accuracy']*100:5.1f}% | Contain={res['attacker_containment_rate']*100:5.1f}% | "
                                      f"Delay={delay_str:4s} | PreAcc={res['pre_crash_accuracy']*100:5.1f}% | Time={dt:.2f}s", flush=True)

    elapsed_all = time.time() - t0_all
    df = pd.DataFrame(records)

    if not smoke:
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"\nSaved full results to {OUTPUT_CSV} ({len(df)} rows).", flush=True)

    # Compute Summary Table: Group by baseline x attack_type x malicious_ratio x n_nodes x flaky_dropout
    summary_df = df.groupby(
        ["baseline", "attack_type", "malicious_ratio", "n_nodes", "flaky_dropout"]
    ).agg({
        "consensus_accuracy": ["mean", "std"],
        "consensus_error_pct": ["mean", "std"],
        "pre_crash_accuracy": ["mean", "std"],
        "attacker_containment_rate": ["mean", "std"],
        "hfqr": ["mean", "std"],
        "detection_delay_epochs": ["mean", "std"],
        "runtime_s": ["mean"]
    }).reset_index()

    # Flatten multi-index columns
    summary_df.columns = [
        "_".join(col).strip("_") if col[1] else col[0]
        for col in summary_df.columns.values
    ]

    if not smoke:
        summary_df.to_csv(SUMMARY_CSV, index=False)
        print(f"Saved grouped summary to {SUMMARY_CSV} ({len(summary_df)} rows).", flush=True)

    print("\n" + "=" * 95, flush=True)
    print(f"EXPERIMENT E4 {'SMOKE' if smoke else 'FULL'} COMPLETED IN {elapsed_all:.2f}s ({elapsed_all/60.0:.2f} min)", flush=True)
    print("=" * 95, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Experiment E4: Baseline Comparisons")
    parser.add_argument("--smoke", action="store_true", help="Run quick smoke test")
    args = parser.parse_args()
    run_experiment(smoke=args.smoke)
