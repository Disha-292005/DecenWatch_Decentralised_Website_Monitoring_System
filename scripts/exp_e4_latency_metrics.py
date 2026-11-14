#!/usr/bin/env python3
"""
scripts/exp_e4_latency_metrics.py
=================================
Post-hoc latency aggregation benchmark for Experiment E4.
Evaluates relative recorded-latency error:
    latency_error = |aggregated_latency - true_latency| / true_latency
under Byzantine telemetry falsification across:
  1. Naive Mean: Unweighted arithmetic mean across all reachable reports.
  2. Naive Median: Unweighted median across all reachable reports.
  3. DecenWatch Mean: Arithmetic mean excluding quarantined nodes (EWMA < 0.38).
  4. DecenWatch Median: Median aggregation excluding quarantined nodes (EWMA < 0.38).
Also records post-quarantine error (epochs 4–15) for both DecenWatch variants.

Operating points:
  - Network scales: N in {10, 20, 50}
  - Attack types: blatant (mixed lies) and subtle (3-10% inflation)
  - Malicious ratios: 10%, 20%, 30%, 40%
  - Flaky noise: 0.0, 0.15
  - Seeds: 42 to 46 (5 seeds)
  - Epochs: 15 per run
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd

logging.getLogger().setLevel(logging.ERROR)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.extend([ROOT, os.path.join(ROOT, "node_service")])

from src.ml_consensus_engine import MLConsensusEngine
from scripts.exp_e1_attack_matrix import AttackReportGenerator, TARGET_URLS

RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_CSV = os.path.join(RESULTS_DIR, "e4_latency_error.csv")
SUM_CSV = os.path.join(RESULTS_DIR, "e4_latency_summary.csv")

SEEDS = [42, 43, 44, 45, 46]
SCALES = [10, 20, 50]
ATTACKS = ["blatant", "subtle"]
MAL_RATIOS = [0.10, 0.20, 0.30, 0.40]
FLAKY = [0.0, 0.15]
N_EPOCHS = 15


def run_latency_benchmark():
    print("=" * 85, flush=True)
    print("EXPERIMENT E4 POST-HOC METRIC: Recorded-Latency Error Evaluation", flush=True)
    print("Methods: (1) Naive Mean, (2) Naive Median, (3) DecenWatch Mean, (4) DecenWatch Median", flush=True)
    print("=" * 85, flush=True)

    records = []
    total_runs = len(SEEDS) * len(SCALES) * len(ATTACKS) * len(MAL_RATIOS) * len(FLAKY)
    run_idx = 0
    t0_all = time.time()

    for sd in SEEDS:
        for n_nodes in SCALES:
            for atk in ATTACKS:
                for mal_ratio in MAL_RATIOS:
                    for flk in FLAKY:
                        run_idx += 1
                        t_start = time.time()

                        generator = AttackReportGenerator(
                            attack_type=atk,
                            lie_type="mixed",
                            wake_epoch=1,
                            flaky_dropout=flk,
                            seed=sd
                        )

                        n_malicious = max(1, int(round(n_nodes * mal_ratio)))
                        node_roles = {f"node_{i}": (i < n_malicious) for i in range(n_nodes)}

                        engine = MLConsensusEngine(node_id="consensus_leader", alpha=0.3)
                        if hasattr(engine.rf_model, "n_jobs"):
                            engine.rf_model.n_jobs = 1
                        if hasattr(engine.iso_model, "n_jobs"):
                            engine.iso_model.n_jobs = 1

                        node_ewma = {nid: 0.95 for nid in node_roles}

                        naive_mean_errs = []
                        naive_med_errs = []
                        dw_mean_errs = []
                        dw_med_errs = []
                        dw_pq_mean_errs = []
                        dw_pq_med_errs = []

                        for epoch in range(1, N_EPOCHS + 1):
                            all_reps = []
                            reps_by_url = {url: [] for url in TARGET_URLS}
                            true_lats_by_url = {url: [] for url in TARGET_URLS}

                            for nid, is_mal in node_roles.items():
                                for url in TARGET_URLS:
                                    rep, lie = generator.generate_report(nid, is_mal, url, epoch)
                                    all_reps.append(rep)
                                    reps_by_url[url].append(rep)
                                    if not is_mal and rep.get("is_reachable", False) and rep.get("response_ms", 0) > 0:
                                        true_lats_by_url[url].append(rep["response_ms"])

                            # ML Feature Extraction & Reputation Update
                            maj_verdicts = {u: True for u in TARGET_URLS}
                            features_list = []
                            for rep in all_reps:
                                feat = engine.extract_features_from_report(rep, majority_verdicts=maj_verdicts)
                                feat["node_id"] = rep["node_id"]
                                features_list.append(feat)

                            raw_scores = engine.calculate_batch_reputation(features_list)
                            node_scores = {nid: [] for nid in node_roles}
                            for i, feat in enumerate(features_list):
                                nid = feat.get("node_id")
                                if nid in node_scores and i < len(raw_scores):
                                    node_scores[nid].append(float(raw_scores[i]))

                            for nid, scores in node_scores.items():
                                avg_score = float(np.mean(scores)) if scores else 0.5
                                node_ewma[nid] = 0.3 * avg_score + 0.7 * node_ewma[nid]

                            # Evaluate recorded latency per URL
                            for url in TARGET_URLS:
                                honest_lats = true_lats_by_url[url]
                                true_lat = float(np.mean(honest_lats)) if honest_lats else 36.0

                                # Reachable reports
                                reachable_reps = [
                                    r for r in reps_by_url[url]
                                    if r.get("is_reachable", False) and r.get("response_ms", 0) > 0
                                ]
                                if not reachable_reps:
                                    continue

                                all_lats = [r["response_ms"] for r in reachable_reps]
                                dw_lats = [
                                    r["response_ms"] for r in reachable_reps
                                    if node_ewma[r["node_id"]] >= 0.38
                                ]
                                if not dw_lats:
                                    dw_lats = all_lats

                                n_mean = float(np.mean(all_lats))
                                n_med = float(np.median(all_lats))
                                dw_mean = float(np.mean(dw_lats))
                                dw_med = float(np.median(dw_lats))

                                err_mean = abs(n_mean - true_lat) / true_lat
                                err_med = abs(n_med - true_lat) / true_lat
                                err_dw_mean = abs(dw_mean - true_lat) / true_lat
                                err_dw_med = abs(dw_med - true_lat) / true_lat

                                naive_mean_errs.append(err_mean)
                                naive_med_errs.append(err_med)
                                dw_mean_errs.append(err_dw_mean)
                                dw_med_errs.append(err_dw_med)

                                if epoch >= 4:
                                    dw_pq_mean_errs.append(err_dw_mean)
                                    dw_pq_med_errs.append(err_dw_med)

                        dt = time.time() - t_start

                        records.append({
                            "seed": sd,
                            "n_nodes": n_nodes,
                            "attack_type": atk,
                            "malicious_ratio": mal_ratio,
                            "flaky_dropout": flk,
                            "naive_mean_error_pct": round(float(np.mean(naive_mean_errs)) * 100.0, 2),
                            "naive_median_error_pct": round(float(np.mean(naive_med_errs)) * 100.0, 2),
                            "decenwatch_mean_error_pct": round(float(np.mean(dw_mean_errs)) * 100.0, 2),
                            "decenwatch_median_error_pct": round(float(np.mean(dw_med_errs)) * 100.0, 2),
                            "decenwatch_post_quarantine_mean_error_pct": round(float(np.mean(dw_pq_mean_errs)) * 100.0, 2) if dw_pq_mean_errs else 0.0,
                            "decenwatch_post_quarantine_median_error_pct": round(float(np.mean(dw_pq_med_errs)) * 100.0, 2) if dw_pq_med_errs else 0.0,
                            "runtime_s": round(dt, 3)
                        })

                        if run_idx % 20 == 0 or run_idx == total_runs:
                            print(f"[{run_idx:03d}/{total_runs:03d}] N={n_nodes:2d} | Atk={atk:7s} | Mal={mal_ratio:.2f} | Flk={flk:.2f} | "
                                  f"NaiveMean={records[-1]['naive_mean_error_pct']:7.1f}% | "
                                  f"NaiveMed={records[-1]['naive_median_error_pct']:5.1f}% | "
                                  f"DW-Mean={records[-1]['decenwatch_mean_error_pct']:5.1f}% | "
                                  f"DW-Med={records[-1]['decenwatch_median_error_pct']:5.1f}% | "
                                  f"DW-PQ-Mean={records[-1]['decenwatch_post_quarantine_mean_error_pct']:5.1f}% | "
                                  f"DW-PQ-Med={records[-1]['decenwatch_post_quarantine_median_error_pct']:5.1f}% | Time={dt:.2f}s", flush=True)

    elapsed_all = time.time() - t0_all
    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved granular latency error runs to {OUT_CSV} ({len(df)} rows).", flush=True)

    summary_df = df.groupby(["attack_type", "malicious_ratio", "n_nodes", "flaky_dropout"]).agg({
        "naive_mean_error_pct": ["mean", "std"],
        "naive_median_error_pct": ["mean", "std"],
        "decenwatch_mean_error_pct": ["mean", "std"],
        "decenwatch_median_error_pct": ["mean", "std"],
        "decenwatch_post_quarantine_mean_error_pct": ["mean", "std"],
        "decenwatch_post_quarantine_median_error_pct": ["mean", "std"]
    }).reset_index()

    summary_df.columns = ["_".join(c).strip("_") if c[1] else c[0] for c in summary_df.columns.values]
    summary_df.to_csv(SUM_CSV, index=False)
    print(f"Saved summary to {SUM_CSV} ({len(summary_df)} rows).\n", flush=True)


if __name__ == "__main__":
    run_latency_benchmark()
