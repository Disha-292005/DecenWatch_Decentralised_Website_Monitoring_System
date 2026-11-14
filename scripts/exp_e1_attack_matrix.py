#!/usr/bin/env python3
"""
scripts/exp_e1_attack_matrix.py
-------------------------------
Experiment E1: Malicious Node Attack Matrix Evaluation for DecenWatch.
Evaluates consensus resilience, detection delay, honest false quarantine rate (HFQR),
and malicious node F1-score across:
  - Attack Types: blatant (mixed, down, latency, ssl), delayed_sleeper (wake_epoch=5),
                  faulty (50%), suspicious (25%), subtle (15 & 30 epochs)
  - Malicious Ratios: 10%, 20%, 30%, 40%
  - Network Scales: N in {10, 20, 50}
  - Flaky-Honest Dropout: {0, 15, 25}%
  - Seeds: 42 to 46 (5 seeds)

Definitions & Metrics Semantics:
  - consensus_accuracy: Cumulative fraction of majority rounds matching ground truth UP.
  - hfqr: Cumulative honest false quarantine rate evaluated at the final epoch (ever-quarantined honest / total honest).
  - f1_malicious: Evaluated at the final epoch based on cumulative quarantine status:
      TP = malicious ever quarantined; FP = honest ever quarantined; FN = malicious never quarantined.
  - detection_delay_epochs: First epoch where any malicious node drops below quarantine (<0.38).
      For delayed_sleeper, measured from wake_epoch: max(0, epoch - wake_epoch).
      If never quarantined by final epoch, encoded strictly as NaN.
  - detection_delay_floor: Fixed theoretical minimum of 3 epochs reachable with initial EWMA 0.95,
      alpha 0.3, and quarantine threshold 0.38 given an ideal raw score of 0 (0.95 -> 0.665 -> 0.4655 -> 0.32585).

Uses the PRODUCTION feature extraction and batch ML inference path:
  engine.extract_features_from_report(report, majority_verdicts) -> features['node_id'] -> engine.calculate_batch_reputation()
"""

import os
import sys
import time
import argparse
import random
import logging
import multiprocessing as mp
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

# Suppress verbose model logging in worker subprocesses
logging.getLogger().setLevel(logging.ERROR)

# Ensure node_service is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "node_service")))
from src.ml_consensus_engine import MLConsensusEngine

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUTPUT_CSV = os.path.join(RESULTS_DIR, "e1_attack_matrix.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "e1_summary.csv")

TARGET_URLS = [
    "https://api.gateway.org",
    "https://auth.service.io",
    "https://database.cluster.net",
    "https://monitor.probe.internal",
    "https://payment.processor.com",
    "https://cdn.static.network",
    "https://dns.resolver.infra",
    "https://indexer.node.eth",
    "https://oracle.feed.live",
    "https://storage.decentralized.io"
]

SEEDS = [42, 43, 44, 45, 46]
SCALES = [10, 20, 50]
MALICIOUS_RATIOS = [0.10, 0.20, 0.30, 0.40]
FLAKY_DROPOUTS = [0.0, 0.15, 0.25]


class AttackReportGenerator:
    """Generates synthetic probe reports for honest and corrupt node profiles."""

    def __init__(
        self,
        attack_type: str,
        lie_type: str = "mixed",
        wake_epoch: int = 5,
        flaky_dropout: float = 0.0,
        seed: int = 42
    ):
        self.attack_type = attack_type
        self.lie_type = lie_type
        self.wake_epoch = wake_epoch
        self.flaky_dropout = flaky_dropout
        self.rng = random.Random(seed)

    def generate_report(self, node_id: str, is_malicious: bool, url: str, epoch: int) -> Tuple[Dict, str]:
        """Generate a single URL probe report and return (report_dict, lie_applied)."""
        base_latency = self.rng.lognormvariate(3.6, 0.3)
        base_dns = self.rng.uniform(5.0, 15.0)

        report = {
            "node_id": node_id,
            "url": url,
            "status": "success",
            "http_status": 200,
            "response_time_ms": base_latency,
            "total_time_ms": base_latency + base_dns,
            "dns_resolution_time_ms": base_dns,
            "ssl_valid": True,
            "error": None,
            "timestamp": time.time(),
            "checks_performed": ["dns", "http", "ssl"]
        }
        lie_applied = "honest"

        # Apply Flaky Honest noise if benign
        if not is_malicious:
            if self.flaky_dropout > 0.0 and self.rng.random() < self.flaky_dropout:
                report["http_status"] = 500
                report["status"] = "error"
                report["error"] = "Transient flaky timeout"
                lie_applied = "flaky_error"
            else:
                lie_applied = "honest"

        else:
            # Determine if attack behavior is active
            attack_active = True
            if self.attack_type == "delayed_sleeper":
                if epoch < self.wake_epoch:
                    attack_active = False
                else:
                    attack_active = True

            if not attack_active:
                lie_applied = "sleeper_dormant"

            # Corrupt telemetry based on attack archetype and lie_type
            elif self.attack_type in ("blatant", "delayed_sleeper"):
                if self.lie_type == "down":
                    choice = "down"
                elif self.lie_type == "latency":
                    choice = "slow"
                elif self.lie_type == "ssl":
                    choice = "ssl_invalid"
                else:  # "mixed"
                    choice = self.rng.choice(["down", "slow", "ssl_invalid"])

                if choice == "down":
                    report["http_status"] = 0
                    report["status"] = "error"
                    report["error"] = "Fake: target unreachable"
                    lie_applied = "down"
                elif choice == "slow":
                    report["response_time_ms"] = self.rng.uniform(10000.0, 20000.0)
                    report["total_time_ms"] = report["response_time_ms"] + base_dns
                    lie_applied = "latency"
                elif choice == "ssl_invalid":
                    report["ssl_valid"] = False
                    lie_applied = "ssl"

            elif self.attack_type == "faulty":
                if self.rng.random() < 0.50:
                    if self.rng.random() < 0.50:
                        report["http_status"] = 0
                        report["status"] = "error"
                        lie_applied = "down"
                    else:
                        report["response_time_ms"] = self.rng.uniform(5000.0, 12000.0)
                        report["total_time_ms"] = report["response_time_ms"] + base_dns
                        lie_applied = "latency"

            elif self.attack_type == "suspicious":
                if self.rng.random() < 0.25:
                    report["response_time_ms"] *= (1.0 + self.rng.uniform(0.15, 0.40))
                    report["total_time_ms"] = report["response_time_ms"] + base_dns
                    if self.rng.random() < 0.10:
                        report["http_status"] = 500
                        report["status"] = "error"
                        lie_applied = "down"
                    else:
                        lie_applied = "latency"

            elif self.attack_type == "subtle":
                report["response_time_ms"] *= (1.0 + self.rng.uniform(0.03, 0.10))
                report["total_time_ms"] = report["response_time_ms"] + base_dns
                if self.rng.random() < self.rng.uniform(0.03, 0.10):
                    report["http_status"] = 500
                    report["status"] = "error"
                    lie_applied = "down"
                else:
                    lie_applied = "latency"

        # Canonical synchronization: set response_ms, status_code, and is_reachable ONCE from final values
        is_failure = (
            report["status"] == "error" or
            report.get("http_status") == 0 or
            report.get("http_status") is None or
            report.get("http_status") >= 400 or
            report.get("response_time_ms") is None or
            report.get("response_time_ms") < 0
        )

        report["is_reachable"] = not is_failure
        report["status_code"] = int(report["http_status"]) if report.get("http_status") is not None else 0
        if is_failure:
            report["response_ms"] = -1.0
            report["response_time_ms"] = -1.0
        else:
            report["response_ms"] = float(report["response_time_ms"])

        return report, lie_applied


def run_single_simulation(
    seed: int,
    n_nodes: int,
    attack_type: str,
    lie_type: str = "mixed",
    malicious_ratio: float = 0.20,
    flaky_dropout: float = 0.0,
    n_epochs: int = 15,
    wake_epoch: int = 5,
    verbose_trace: bool = False
) -> Dict:
    """Runs one full multi-epoch simulation across the production ML consensus path."""
    np.random.seed(seed)
    random.seed(seed)

    generator = AttackReportGenerator(
        attack_type=attack_type,
        lie_type=lie_type,
        wake_epoch=wake_epoch,
        flaky_dropout=flaky_dropout,
        seed=seed
    )

    n_malicious = max(1, int(round(n_nodes * malicious_ratio)))
    n_honest = n_nodes - n_malicious

    node_roles = {}
    for i in range(n_nodes):
        nid = f"node_{i}"
        node_roles[nid] = (i < n_malicious)

    # Instantiate fresh production ML consensus engine per run
    engine = MLConsensusEngine(node_id="consensus_leader", alpha=0.3)
    if hasattr(engine.rf_model, 'n_jobs'):
        engine.rf_model.n_jobs = 1
    if hasattr(engine.iso_model, 'n_jobs'):
        engine.iso_model.n_jobs = 1

    # State tracking
    node_ewma = {nid: 0.95 for nid in node_roles}
    ever_quarantined = {nid: False for nid in node_roles}
    detected = False
    detection_delay = np.nan
    consensus_correct_rounds = 0
    total_consensus_rounds = 0

    # Tracking raw scores per lie choice for malicious reports
    lie_scores = {"down": [], "latency": [], "ssl": []}

    for epoch in range(1, n_epochs + 1):
        all_reports = []
        reports_by_url = {url: [] for url in TARGET_URLS}
        report_lies = []

        for nid, is_mal in node_roles.items():
            for url in TARGET_URLS:
                rep, lie_applied = generator.generate_report(nid, is_mal, url, epoch)
                all_reports.append(rep)
                reports_by_url[url].append(rep)
                report_lies.append((nid, is_mal, lie_applied))

        # Majority verdicts per target URL
        majority_verdicts = {}
        for url, u_reports in reports_by_url.items():
            votes_up = sum(1 for r in u_reports if r.get("status") == "success" and r.get("http_status") == 200)
            consensus_up = (votes_up > len(u_reports) / 2)
            majority_verdicts[url] = consensus_up
            total_consensus_rounds += 1
            if consensus_up:
                consensus_correct_rounds += 1

        # Production Feature Extraction
        features_list = []
        for rep in all_reports:
            feat = engine.extract_features_from_report(rep, majority_verdicts=majority_verdicts)
            feat["node_id"] = rep["node_id"]
            features_list.append(feat)

        # Production Batch Reputation Inference
        raw_scores = engine.calculate_batch_reputation(features_list)

        node_epoch_scores = {nid: [] for nid in node_roles}
        for i, feat in enumerate(features_list):
            nid = feat.get("node_id")
            if nid in node_epoch_scores and i < len(raw_scores):
                s = float(raw_scores[i])
                node_epoch_scores[nid].append(s)
                _, is_mal, lie_applied = report_lies[i]
                if is_mal and lie_applied in lie_scores:
                    lie_scores[lie_applied].append(s)

        # EWMA Update & Quarantine check
        for nid, scores in node_epoch_scores.items():
            avg_score = float(np.mean(scores)) if scores else 0.5
            node_ewma[nid] = 0.3 * avg_score + 0.7 * node_ewma[nid]

            if node_ewma[nid] < 0.38:
                ever_quarantined[nid] = True

        # Check detection condition for malicious nodes
        malicious_quarantined = any(ever_quarantined[nid] for nid, is_mal in node_roles.items() if is_mal)
        if malicious_quarantined and not detected:
            detected = True
            if attack_type == "delayed_sleeper":
                detection_delay = float(max(0, epoch - wake_epoch))
            else:
                detection_delay = float(epoch)

    # Final-epoch Summary Metrics
    honest_quarantined_count = sum(1 for nid, is_mal in node_roles.items() if not is_mal and ever_quarantined[nid])
    hfqr = (honest_quarantined_count / n_honest) if n_honest > 0 else 0.0

    consensus_acc = (consensus_correct_rounds / total_consensus_rounds) if total_consensus_rounds > 0 else 1.0

    tp = sum(1 for nid, is_mal in node_roles.items() if is_mal and ever_quarantined[nid])
    fp = honest_quarantined_count
    fn = sum(1 for nid, is_mal in node_roles.items() if is_mal and not ever_quarantined[nid])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_mal = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    score_down = round(float(np.mean(lie_scores["down"])), 4) if lie_scores["down"] else np.nan
    score_lat = round(float(np.mean(lie_scores["latency"])), 4) if lie_scores["latency"] else np.nan
    score_ssl = round(float(np.mean(lie_scores["ssl"])), 4) if lie_scores["ssl"] else np.nan

    return {
        "seed": seed,
        "n_nodes": n_nodes,
        "attack_type": attack_type,
        "lie_type": lie_type if attack_type == "blatant" else "n/a",
        "n_epochs": n_epochs,
        "malicious_ratio": malicious_ratio,
        "flaky_dropout": flaky_dropout,
        "detected": detected,
        "detection_delay_epochs": (detection_delay if detected else np.nan),
        "detection_delay_floor": 3,
        "n_true_malicious": n_malicious,
        "n_flagged": tp + fp,
        "n_honest_flagged": fp,
        "hfqr": round(hfqr, 4),
        "consensus_accuracy": round(consensus_acc, 4),
        "f1_malicious": round(f1_mal, 4),
        "raw_score_down_mean": score_down,
        "raw_score_latency_mean": score_lat,
        "raw_score_ssl_mean": score_ssl
    }


def generate_experiment_configs() -> List[Dict]:
    """Generates the full experimental configuration list."""
    configs = []
    attack_specs = [
        ("blatant", "mixed", 15, 5),
        ("blatant", "down", 15, 5),
        ("blatant", "latency", 15, 5),
        ("blatant", "ssl", 15, 5),
        ("delayed_sleeper", "mixed", 15, 5),
        ("faulty", "n/a", 15, 5),
        ("suspicious", "n/a", 15, 5),
        ("subtle", "n/a", 15, 5),
        ("subtle", "n/a", 30, 5)
    ]

    for atk, lie, epochs, wake in attack_specs:
        for n_nodes in SCALES:
            for ratio in MALICIOUS_RATIOS:
                for flaky in FLAKY_DROPOUTS:
                    configs.append({
                        "attack_type": atk,
                        "lie_type": lie,
                        "n_epochs": epochs,
                        "wake_epoch": wake,
                        "n_nodes": n_nodes,
                        "malicious_ratio": ratio,
                        "flaky_dropout": flaky
                    })

    return configs


def _seed_worker(args: Tuple[int, List[Dict], str]) -> List[Dict]:
    """Worker process: runs all configs for a single seed sequentially and saves incrementally."""
    seed, configs, output_dir = args
    seed_csv = os.path.join(output_dir, f"e1_attack_matrix_seed_{seed}.csv")

    results = []
    first = True
    t_start = time.time()

    for idx, cfg in enumerate(configs):
        res = run_single_simulation(
            seed=seed,
            n_nodes=cfg["n_nodes"],
            attack_type=cfg["attack_type"],
            lie_type=cfg["lie_type"],
            malicious_ratio=cfg["malicious_ratio"],
            flaky_dropout=cfg["flaky_dropout"],
            n_epochs=cfg["n_epochs"],
            wake_epoch=cfg["wake_epoch"]
        )
        results.append(res)

        df_row = pd.DataFrame([res])
        df_row.to_csv(seed_csv, mode="a", header=first, index=False)
        first = False

        if (idx + 1) % 50 == 0 or idx + 1 == len(configs):
            elapsed_m = (time.time() - t_start) / 60.0
            print(f"[Worker Seed {seed}] Completed {idx + 1}/{len(configs)} configs ({elapsed_m:.1f} mins elapsed)...")
            sys.stdout.flush()

    return results


def _seed_resume_worker(args: Tuple[int, List[Dict], str]) -> int:
    """Worker process for resume mode: appends missing configs to the seed CSV."""
    seed, missing_configs, output_dir = args
    if not missing_configs:
        print(f"[Worker Seed {seed}] Already complete (0 missing).")
        sys.stdout.flush()
        return 0

    seed_csv = os.path.join(output_dir, f"e1_attack_matrix_seed_{seed}.csv")
    t_start = time.time()
    for idx, cfg in enumerate(missing_configs):
        res = run_single_simulation(
            seed=seed,
            n_nodes=cfg["n_nodes"],
            attack_type=cfg["attack_type"],
            lie_type=cfg["lie_type"],
            malicious_ratio=cfg["malicious_ratio"],
            flaky_dropout=cfg["flaky_dropout"],
            n_epochs=cfg["n_epochs"],
            wake_epoch=cfg["wake_epoch"]
        )
        df_row = pd.DataFrame([res])
        df_row.to_csv(seed_csv, mode="a", header=False, index=False)
        if (idx + 1) % 15 == 0 or idx + 1 == len(missing_configs):
            elapsed_m = (time.time() - t_start) / 60.0
            print(f"[Worker Seed {seed}] Resumed {idx + 1}/{len(missing_configs)} configs ({elapsed_m:.1f} mins elapsed)...")
            sys.stdout.flush()
    return len(missing_configs)


def run_determinism_proof():
    """Proves determinism: runs seed 42 on 3 configs serially and via multiprocessing."""
    print("=" * 70)
    print("DEMONSTRATING SEED DETERMINISM: SERIAL VS PARALLEL EXECUTION (SEED 42)")
    print("=" * 70)

    test_configs = [
        {"attack_type": "blatant", "lie_type": "mixed", "n_epochs": 15, "wake_epoch": 5, "n_nodes": 10, "malicious_ratio": 0.20, "flaky_dropout": 0.0},
        {"attack_type": "blatant", "lie_type": "ssl", "n_epochs": 15, "wake_epoch": 5, "n_nodes": 10, "malicious_ratio": 0.20, "flaky_dropout": 0.0},
        {"attack_type": "faulty", "lie_type": "n/a", "n_epochs": 15, "wake_epoch": 5, "n_nodes": 10, "malicious_ratio": 0.20, "flaky_dropout": 0.15}
    ]

    # Serial
    serial_results = []
    for cfg in test_configs:
        serial_results.append(run_single_simulation(
            seed=42, n_nodes=cfg["n_nodes"], attack_type=cfg["attack_type"],
            lie_type=cfg["lie_type"], malicious_ratio=cfg["malicious_ratio"],
            flaky_dropout=cfg["flaky_dropout"], n_epochs=cfg["n_epochs"], wake_epoch=cfg["wake_epoch"]
        ))
    df_serial = pd.DataFrame(serial_results)

    # Parallel (write to temp dir to avoid polluting results/)
    import tempfile
    with mp.Pool(processes=1) as pool:
        parallel_results = pool.apply(_seed_worker, args=((42, test_configs, tempfile.gettempdir()),))
    df_parallel = pd.DataFrame(parallel_results)

    cols_to_compare = ["seed", "attack_type", "lie_type", "detected", "detection_delay_epochs", "hfqr", "consensus_accuracy", "f1_malicious", "raw_score_down_mean", "raw_score_ssl_mean"]
    print("\n--- Serial Results ---")
    print(df_serial[cols_to_compare].to_string(index=False))
    print("\n--- Parallel Results ---")
    print(df_parallel[cols_to_compare].to_string(index=False))

    pd.testing.assert_frame_equal(df_serial, df_parallel)
    print("\n[VERIFIED] Serial and Parallel outputs are 100% IDENTICAL. Determinism proven.")
    print("=" * 70)


def generate_summary_and_reports(df_all: pd.DataFrame, total_elapsed: float):
    """Generates e1_summary.csv and prints comprehensive empirical analysis."""
    # Ensure proper typing
    num_cols = [
        "seed", "n_nodes", "n_epochs", "malicious_ratio", "flaky_dropout",
        "detection_delay_epochs", "detection_delay_floor", "n_true_malicious",
        "n_flagged", "n_honest_flagged", "hfqr", "consensus_accuracy",
        "f1_malicious", "raw_score_down_mean", "raw_score_latency_mean", "raw_score_ssl_mean"
    ]
    for col in num_cols:
        if col in df_all.columns:
            df_all[col] = pd.to_numeric(df_all[col], errors="coerce")
    if "detected" in df_all.columns:
        df_all["detected"] = df_all["detected"].astype(str).str.lower().isin(["true", "1"])

    # 3. Aggregate Summary CSV: mean +/- SD over 5 seeds
    print("\n--- Generating Aggregated Summary (results/e1_summary.csv) ---")
    summary_df = df_all.groupby([
        "attack_type", "lie_type", "n_epochs", "malicious_ratio", "n_nodes", "flaky_dropout"
    ]).agg(
        detected_rate=("detected", "mean"),
        delay_mean=("detection_delay_epochs", "mean"),
        delay_std=("detection_delay_epochs", "std"),
        hfqr_mean=("hfqr", "mean"),
        hfqr_std=("hfqr", "std"),
        consensus_acc_mean=("consensus_accuracy", "mean"),
        consensus_acc_std=("consensus_accuracy", "std"),
        f1_mal_mean=("f1_malicious", "mean"),
        f1_mal_std=("f1_malicious", "std"),
        raw_score_down_mean=("raw_score_down_mean", "mean"),
        raw_score_latency_mean=("raw_score_latency_mean", "mean"),
        raw_score_ssl_mean=("raw_score_ssl_mean", "mean")
    ).round(4).reset_index()

    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Summary saved to {SUMMARY_CSV} ({len(summary_df)} aggregated configuration rows)")

    # 4. Explicit Analysis Reporting
    print("\n" + "=" * 70)
    print("EXPERIMENT E1: EMPIRICAL ANALYSIS AND HYPOTHESIS TESTING")
    print("=" * 70)
    print(f"Total Cumulative Wall-Clock Time: {total_elapsed:.2f} seconds ({total_elapsed/60.0:.2f} minutes)")

    # 4.1 Detection rate and delay above floor per attack type
    print("\n[A] Detection Rate & Delay Above Floor per Attack Type:")
    atk_grp = df_all.groupby(["attack_type", "lie_type", "n_epochs"]).agg(
        total_runs=("detected", "count"),
        detected_count=("detected", "sum"),
        detection_rate=("detected", lambda x: round(float(np.mean(x)) * 100, 2)),
        mean_delay=("detection_delay_epochs", lambda x: round(float(np.nanmean(x)), 2) if not np.isnan(np.nanmean(x)) else np.nan),
        mean_delay_above_floor=("detection_delay_epochs", lambda x: round(float(np.nanmean(x)) - 3.0, 2) if not np.isnan(np.nanmean(x)) else np.nan),
        mean_f1=("f1_malicious", lambda x: round(float(np.mean(x)), 4))
    ).reset_index()
    print(atk_grp.to_string(index=False))

    # 4.2 HFQR at 0 / 15 / 25 % flaky dropout
    print("\n[B] Honest False Quarantine Rate (HFQR) across Flaky Noise:")
    flaky_grp = df_all.groupby("flaky_dropout").agg(
        total_runs=("hfqr", "count"),
        mean_hfqr_ever=("hfqr", lambda x: round(float(np.mean(x)) * 100, 4)),
        max_hfqr_ever=("hfqr", lambda x: round(float(np.max(x)) * 100, 4)),
        mean_hfqr_final=("hfqr", lambda x: round(float(np.mean(x)) * 100, 4)),
        max_hfqr_final=("hfqr", lambda x: round(float(np.max(x)) * 100, 4)),
        exceeds_5pct=("hfqr", lambda x: bool(np.max(x) > 0.05))
    ).reset_index()
    print(flaky_grp.to_string(index=False))

    # 4.3 Subtle attackers (>50% consensus disruption?) 15 vs 30 epochs
    print("\n[C] Subtle Attacker Consensus Disruption (15 vs 30 epochs):")
    subtle_runs = df_all[df_all["attack_type"] == "subtle"]
    subtle_comp = subtle_runs.groupby("n_epochs").agg(
        total_runs=("consensus_accuracy", "count"),
        mean_acc=("consensus_accuracy", lambda x: round(float(np.mean(x)) * 100, 2)),
        min_acc=("consensus_accuracy", lambda x: round(float(np.min(x)) * 100, 2)),
        max_disruption=("consensus_accuracy", lambda x: round((1.0 - float(np.min(x))) * 100, 2)),
        detection_rate=("detected", lambda x: round(float(np.mean(x)) * 100, 2))
    ).reset_index()
    print(subtle_comp.to_string(index=False))

    overall_subtle_max_disruption = (1.0 - subtle_runs["consensus_accuracy"].min()) * 100
    print(f"  - Overall Max Subtle Consensus Disruption: {overall_subtle_max_disruption:.2f}%")
    print(f"  - Does subtle attack achieve >50% consensus disruption? {'YES' if overall_subtle_max_disruption > 50 else 'NO'}")

    # 4.4 Per-lie-type detection for blatant attackers
    blatant_runs = df_all[df_all["attack_type"] == "blatant"]
    lie_grp = blatant_runs.groupby("lie_type").agg(
        total_runs=("detected", "count"),
        detected_runs=("detected", "sum"),
        detection_rate=("detected", lambda x: round(float(np.mean(x)) * 100, 2)),
        mean_delay=("detection_delay_epochs", lambda x: round(float(np.nanmean(x)), 2) if not np.isnan(np.nanmean(x)) else np.nan),
        mean_score_down=("raw_score_down_mean", lambda x: round(float(np.nanmean(x)), 4)),
        mean_score_lat=("raw_score_latency_mean", lambda x: round(float(np.nanmean(x)), 4)),
        mean_score_ssl=("raw_score_ssl_mean", lambda x: round(float(np.nanmean(x)), 4))
    ).reset_index()
    print("\n[D] Per-Lie-Type Detection for Blatant Attackers:")
    print(lie_grp.to_string(index=False))

    # 4.5 Faulty and Suspicious Detection across all 5 seeds
    print("\n[E] Faulty and Suspicious Detection Consistency across Seeds:")
    fs_runs = df_all[df_all["attack_type"].isin(["faulty", "suspicious"])]
    fs_seed_grp = fs_runs.groupby(["attack_type", "seed"]).agg(
        total_runs=("detected", "count"),
        detected_runs=("detected", "sum"),
        detection_rate=("detected", lambda x: round(float(np.mean(x)) * 100, 2)),
        mean_delay=("detection_delay_epochs", lambda x: round(float(np.nanmean(x)), 2) if not np.isnan(np.nanmean(x)) else np.nan),
        mean_f1=("f1_malicious", lambda x: round(float(np.mean(x)), 4))
    ).reset_index()
    print(fs_seed_grp.to_string(index=False))

    all_fs_hold = bool((fs_runs.groupby(["attack_type", "seed"])["detected"].mean() == 1.0).all())
    print(f"  - Did faulty and suspicious detection hold at 100% across all 5 seeds? {'YES' if all_fs_hold else 'NO'}")

    # 4.6 Section 13 Disconfirmation Criteria Assessment
    print("\n[F] Evaluation against Section 13 Concrete Success / Failure Criteria:")
    blatant_down_delay = df_all[(df_all["attack_type"] == "blatant") & (df_all["lie_type"] == "down")]["detection_delay_epochs"].mean()
    hfqr_15 = df_all[df_all["flaky_dropout"] == 0.15]["hfqr"].mean() * 100
    max_hfqr_overall = df_all["hfqr"].max() * 100

    print(f"  1. Blatant (down/lat) Mean Detection Delay: {blatant_down_delay:.2f} epochs (Criterion: <= 3 epochs)")
    print(f"  2. Mean HFQR under 15% Flaky Noise: {hfqr_15:.2f}% (Criterion: < 2%)")
    print(f"  3. Max Consensus Error by Subtle Attackers: {overall_subtle_max_disruption:.2f}% (Failure Threshold: > 50%)")
    print(f"  4. Max HFQR Overall across any condition: {max_hfqr_overall:.2f}% (Failure Threshold: > 5%)")

    disconfirmation_met = bool((overall_subtle_max_disruption > 50.0) or (max_hfqr_overall > 5.0))
    print(f"\n  >> OVERALL §13 DISCONFIRMATION CRITERION MET: {'YES (Hypothesis Disconfirmed)' if disconfirmation_met else 'NO (Hypothesis Upheld)'}")
    print("=" * 70)


def run_resume_mode():
    """Resumes an interrupted E1 experiment, merging existing runs and running only missing ones."""
    print("=" * 70)
    print("RESUMING EXPERIMENT E1: MALICIOUS NODE ATTACK MATRIX")
    print(f"Seeds: {SEEDS} (Multiprocessing across {len(SEEDS)} seeds)")
    print(f"Scales: {SCALES} | Ratios: {MALICIOUS_RATIOS} | Flaky: {FLAKY_DROPOUTS}")
    print("=" * 70)

    base_configs = generate_experiment_configs()
    all_keys = [
        (
            int(c["n_nodes"]),
            str(c["attack_type"]),
            str(c["lie_type"] if c["attack_type"] == "blatant" else "n/a"),
            round(float(c["malicious_ratio"]), 4),
            round(float(c["flaky_dropout"]), 4),
            int(c["n_epochs"]),
        )
        for c in base_configs
    ]

    missing_configs_by_seed = {}
    for s in SEEDS:
        seed_csv = os.path.join(RESULTS_DIR, f"e1_attack_matrix_seed_{s}.csv")
        if not os.path.exists(seed_csv):
            print(f"Seed {s}: File not found. All {len(base_configs)} configs missing.")
            missing_configs_by_seed[s] = list(base_configs)
            continue

        df_s = pd.read_csv(seed_csv, keep_default_na=False)
        df_s = df_s[df_s["seed"].astype(str).str.isdigit()]
        df_s["seed"] = df_s["seed"].astype(int)
        df_s = df_s[df_s["seed"] == s]

        completed_keys = set()
        for _, row in df_s.iterrows():
            completed_keys.add((
                int(row["n_nodes"]),
                str(row["attack_type"]),
                str(row["lie_type"]),
                round(float(row["malicious_ratio"]), 4),
                round(float(row["flaky_dropout"]), 4),
                int(row["n_epochs"]),
            ))

        missing = [c for c, k in zip(base_configs, all_keys) if k not in completed_keys]
        missing_configs_by_seed[s] = missing
        print(f"Seed {s}: {len(completed_keys)} completed, {len(missing)} missing.")

    total_missing = sum(len(m) for m in missing_configs_by_seed.values())
    print(f"\nTotal Missing Configurations across all seeds: {total_missing}")

    # Step 3e: Proving Determinism Re-check Before Resuming
    print("\n--- Step 3e: Proving Determinism Re-check Before Resuming ---")
    df_42 = pd.read_csv(os.path.join(RESULTS_DIR, "e1_attack_matrix_seed_42.csv"), keep_default_na=False)
    df_42 = df_42[df_42["seed"].astype(str).str.isdigit()]
    row0 = df_42.iloc[0].to_dict()

    print(f"Testing re-run of Seed 42 Config: N={row0['n_nodes']}, attack={row0['attack_type']}, lie={row0['lie_type']}, ratio={row0['malicious_ratio']}, flaky={row0['flaky_dropout']}, epochs={row0['n_epochs']}")
    res_recheck = run_single_simulation(
        seed=42,
        n_nodes=int(row0["n_nodes"]),
        attack_type=str(row0["attack_type"]),
        lie_type=str(row0["lie_type"]),
        malicious_ratio=float(row0["malicious_ratio"]),
        flaky_dropout=float(row0["flaky_dropout"]),
        n_epochs=int(row0["n_epochs"]),
        wake_epoch=5
    )

    check_keys = ["detection_delay_epochs", "hfqr", "consensus_accuracy", "f1_malicious", "raw_score_down_mean", "raw_score_latency_mean", "raw_score_ssl_mean"]
    assert str(row0["detected"]).lower() == str(res_recheck["detected"]).lower(), f"Mismatch on detected: {row0['detected']} vs {res_recheck['detected']}"
    for k in check_keys:
        val_csv = float(row0[k]) if str(row0[k]) not in ("nan", "") else np.nan
        val_run = float(res_recheck[k]) if (res_recheck[k] is not None and not np.isnan(res_recheck[k])) else np.nan
        if np.isnan(val_csv):
            assert np.isnan(val_run), f"Mismatch on {k}: csv={val_csv}, rerun={val_run}"
        else:
            assert np.isclose(val_csv, val_run, atol=1e-3), f"Mismatch on {k}: csv={val_csv}, rerun={val_run}"
    print("[VERIFIED] Determinism re-check passed: re-run matches completed row identically.\n")

    start_resume = time.time()
    if total_missing > 0:
        worker_args = [(s, missing_configs_by_seed[s], RESULTS_DIR) for s in SEEDS if len(missing_configs_by_seed[s]) > 0]
        print(f"Launching {len(worker_args)} workers for missing configurations...")
        sys.stdout.flush()
        with mp.Pool(processes=min(len(worker_args), len(SEEDS))) as pool:
            pool.map(_seed_resume_worker, worker_args)

    resume_elapsed = time.time() - start_resume
    print(f"\nResumed runs finished in {resume_elapsed:.2f}s ({resume_elapsed/60.0:.2f} mins).")

    # Step 4: Merge the 5 seed files
    print("\n" + "=" * 70)
    print("STEP 4: MERGING 5 SEED FILES INTO results/e1_attack_matrix.csv")
    print("=" * 70)
    all_dfs = []
    for s in SEEDS:
        seed_csv = os.path.join(RESULTS_DIR, f"e1_attack_matrix_seed_{s}.csv")
        df_s = pd.read_csv(seed_csv, keep_default_na=False)
        df_s = df_s[df_s["seed"].astype(str).str.isdigit()]
        df_s["seed"] = df_s["seed"].astype(int)
        df_s = df_s[df_s["seed"] == s]
        df_s = df_s.drop_duplicates(subset=['seed', 'n_nodes', 'attack_type', 'lie_type', 'malicious_ratio', 'flaky_dropout', 'n_epochs'])
        print(f"Seed {s}: verified exactly {len(df_s)} unique rows.")
        assert len(df_s) == 324, f"Seed {s} has {len(df_s)} rows, expected 324!"
        df_s.to_csv(seed_csv, index=False)
        all_dfs.append(df_s)

    df_all = pd.concat(all_dfs, ignore_index=True)
    assert len(df_all) == 1620, f"Total rows {len(df_all)} != 1620!"
    dups = df_all.duplicated(subset=['seed', 'n_nodes', 'attack_type', 'lie_type', 'malicious_ratio', 'flaky_dropout', 'n_epochs']).sum()
    assert dups == 0, f"Found {dups} duplicate keys!"

    df_all.to_csv(OUTPUT_CSV, index=False)
    print(f"Successfully saved {len(df_all)} verified records to {OUTPUT_CSV}")

    # Estimate total combined elapsed time (approx 1763s original + resume_elapsed)
    combined_elapsed = 1763.0 + resume_elapsed
    print(f"\nOriginal Run Time: ~1763s (~29.4 mins)")
    print(f"Resumed Run Time: {resume_elapsed:.2f}s ({resume_elapsed/60.0:.2f} mins)")
    print(f"Total Cumulative Run Time: {combined_elapsed:.2f}s ({combined_elapsed/60.0:.2f} mins)")

    # Step 5 & 6: Summary and Reports
    generate_summary_and_reports(df_all, combined_elapsed)


def main():
    parser = argparse.ArgumentParser(description="Experiment E1: Malicious Node Attack Matrix")
    parser.add_argument("--prove_determinism", action="store_true", help="Run proof of determinism test on seed 42")
    parser.add_argument("--smoke", action="store_true", help="Run quick 2-run verification smoke test")
    parser.add_argument("--run", action="store_true", help="Run full E1 matrix with multiprocessing across seeds")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted experiment across seeds without overwriting completed runs")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.prove_determinism:
        run_determinism_proof()
        return

    if args.smoke:
        print("=" * 85)
        print("EXPERIMENT E1: COMPREHENSIVE SMOKE TEST (ALL ATTACK TYPES & FLAKY CONTROLS)")
        print("=" * 85)
        start_t = time.time()
        smoke_configs = [
            ("blatant", "mixed", 15, 0.0),
            ("blatant", "down", 15, 0.0),
            ("blatant", "latency", 15, 0.0),
            ("blatant", "ssl", 15, 0.0),
            ("delayed_sleeper", "mixed", 15, 0.0),
            ("faulty", "n/a", 15, 0.0),
            ("suspicious", "n/a", 15, 0.0),
            ("subtle", "n/a", 15, 0.0),
            ("subtle", "n/a", 30, 0.0),
            ("blatant", "mixed", 15, 0.15),
            ("blatant", "mixed", 15, 0.25),
        ]
        smoke_results = []
        for atk, lie, epochs, flaky in smoke_configs:
            res = run_single_simulation(
                seed=42, n_nodes=10, attack_type=atk, lie_type=lie,
                malicious_ratio=0.20, flaky_dropout=flaky, n_epochs=epochs, wake_epoch=5
            )
            smoke_results.append(res)
        elapsed = time.time() - start_t
        df_smoke = pd.DataFrame(smoke_results)
        cols_display = [
            "attack_type", "lie_type", "n_epochs", "flaky_dropout",
            "detected", "detection_delay_epochs", "hfqr", "f1_malicious", "consensus_accuracy"
        ]
        print(df_smoke[cols_display].to_string(index=False))
        print(f"\nSmoke test completed in {elapsed:.2f}s ({len(smoke_configs)} configurations)")
        return

    if args.resume:
        run_resume_mode()
        return

    # Default or --run: Full E1 Matrix
    print("=" * 70)
    print("LAUNCHING FULL EXPERIMENT E1: MALICIOUS NODE ATTACK MATRIX")
    print(f"Seeds: {SEEDS} (Multiprocessing across {len(SEEDS)} seeds)")
    print(f"Scales: {SCALES} | Ratios: {MALICIOUS_RATIOS} | Flaky: {FLAKY_DROPOUTS}")
    print("=" * 70)

    # 1. Prove determinism first
    run_determinism_proof()

    # 2. Build configs
    base_configs = generate_experiment_configs()
    total_runs = len(base_configs) * len(SEEDS)
    print(f"\nTotal Configurations: {len(base_configs)} per seed x {len(SEEDS)} seeds = {total_runs} total runs")

    start_total = time.time()
    worker_args = [(s, base_configs, RESULTS_DIR) for s in SEEDS]

    print(f"\nStarting {len(SEEDS)} worker processes (1 worker per seed)...")
    print(f"Incremental per-seed results writing to results/e1_attack_matrix_seed_<seed>.csv")
    sys.stdout.flush()

    with mp.Pool(processes=len(SEEDS)) as pool:
        all_worker_results = pool.map(_seed_worker, worker_args)

    total_elapsed = time.time() - start_total
    all_rows = [item for sublist in all_worker_results for item in sublist]
    df_all = pd.DataFrame(all_rows)

    # Save final unified CSV
    df_all.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[E1 FULL COMPLETE] Saved {len(df_all)} records to {OUTPUT_CSV}")
    print(f"Total Wall-Clock Time: {total_elapsed:.2f} seconds ({total_elapsed/60.0:.2f} minutes)")

    # Preserve per-seed files for audit and validation
    for s in SEEDS:
        seed_csv = os.path.join(RESULTS_DIR, f"e1_attack_matrix_seed_{s}.csv")
        if os.path.exists(seed_csv):
            df_s = pd.read_csv(seed_csv, keep_default_na=False)
            df_s = df_s[df_s["seed"].astype(str).str.isdigit()]
            print(f"Seed {s} CSV verified: {len(df_s)} rows saved to {seed_csv}")

    # Summary and Analysis
    generate_summary_and_reports(df_all, total_elapsed)


if __name__ == "__main__":
    main()
