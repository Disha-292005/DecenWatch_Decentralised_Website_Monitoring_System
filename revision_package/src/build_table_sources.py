#!/usr/bin/env python3
"""
src/build_table_sources.py
Builds data/table_sources.json mapping each table cell in text/*.md to its
corresponding source CSV file, row, and column.
"""

import os
import re
import json
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
TEXT_DIR = os.path.join(BASE_DIR, "text")

def build_mapping():
    # Load all relevant dataframes
    sec_sum = pd.read_csv(os.path.join(DATA_DIR, "security_ablation_summary.csv")).set_index("config")
    mit_df = pd.read_csv(os.path.join(DATA_DIR, "mitigation_metrics_summary.csv")).set_index("config")
    time_df = pd.read_csv(os.path.join(DATA_DIR, "component_timing_summary.csv")).set_index("component")
    det_df = pd.read_csv(os.path.join(DATA_DIR, "detection_ablation.csv"))
    det_diff = pd.read_csv(os.path.join(DATA_DIR, "detection_paired_differences.csv")).set_index("comparison")
    hard_df = pd.read_csv(os.path.join(DATA_DIR, "detection_hard_cv.csv"))
    hard_diff = pd.read_csv(os.path.join(DATA_DIR, "detection_hard_paired_differences.csv")).set_index("comparison")
    decomp_df = pd.read_csv(os.path.join(DATA_DIR, "canonical_decomposition.csv")).set_index("nodes")

    mapping = {
        "description": "Mapping from Markdown table cell to source CSV file, row, and column for strengthened V1 verification.",
        "tables": {
            "[Table abl_design]": {
                "file": "text/ch5_5.5.12_ablation.md",
                "source_file": "data/security_ablation_summary.csv",
                "row_key": "config",
                "rows": {
                    "A0": {"Active Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": "A0", "col": "shards", "expected": 6}},
                    "A1": {"Active Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": "A1", "col": "shards", "expected": 1}},
                    "A2": {"Active Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": "A2", "col": "shards", "expected": 6}},
                    "A3": {"Active Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": "A3", "col": "shards", "expected": 6}},
                    "A4": {"Active Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": "A4", "col": "shards", "expected": 6}},
                    "A5": {"Active Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": "A5", "col": "shards", "expected": 6}},
                    "A6": {"Active Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": "A6", "col": "shards", "expected": 6}},
                    "A8": {"Active Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": "A8", "col": "shards", "expected": 1}}
                }
            },
            "[Table abl_security]": {
                "file": "text/ch5_5.5.12_ablation.md",
                "source_file": "data/security_ablation_summary.csv",
                "row_key": "config",
                "rows": {}
            },
            "[Table abl_p2_sweep]": {
                "file": "text/ch5_5.5.12_ablation.md",
                "source_file": "data/security_p2_summary.csv",
                "row_key": "f",
                "rows": {}
            },
            "[Table abl_participation]": {
                "file": "text/ch5_5.5.12_ablation.md",
                "source_file": "data/mitigation_metrics_summary.csv",
                "row_key": "config",
                "rows": {}
            },
            "[Table abl_overhead]": {
                "file": "text/ch5_5.5.12_ablation.md",
                "source_file": "data/component_timing_summary.csv",
                "row_key": "component",
                "rows": {}
            },
            "[Table abl_canonical_decomp]": {
                "file": "text/ch5_5.5.12_ablation.md",
                "source_file": "data/canonical_decomposition.csv",
                "row_key": "nodes",
                "rows": {}
            },
            "[Table app_det_primary]": {
                "file": "text/appendix_detection_ablation.md",
                "source_file": "data/detection_ablation.csv",
                "row_key": "model",
                "rows": {}
            },
            "[Table app_det_primary_diff]": {
                "file": "text/appendix_detection_ablation.md",
                "source_file": "data/detection_paired_differences.csv",
                "row_key": "comparison",
                "rows": {}
            },
            "[Table app_det_hard]": {
                "file": "text/appendix_detection_ablation.md",
                "source_file": "data/detection_hard_cv.csv",
                "row_key": "model",
                "rows": {}
            },
            "[Table app_det_hard_diff]": {
                "file": "text/appendix_detection_ablation.md",
                "source_file": "data/detection_hard_paired_differences.csv",
                "row_key": "comparison",
                "rows": {}
            }
        }
    }

    # Populate [Table abl_security]
    for cfg in ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8"]:
        r = sec_sum.loc[cfg]
        mapping["tables"]["[Table abl_security]"]["rows"][cfg] = {
            "Shards ($k$)": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "shards", "expected": 1 if cfg in ["A1", "A8"] else 6},
            "mean_attack_pct": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "mean_attack_pct", "expected": round(float(r["mean_attack_pct"]), 2)},
            "sd_attack_pct": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "sd_attack_pct", "expected": round(float(r["sd_attack_pct"]), 2)},
            "ci95_lo": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "ci95_lo", "expected": round(float(r["ci95_lo"]), 2)},
            "ci95_hi": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "ci95_hi", "expected": round(float(r["ci95_hi"]), 2)},
            "mal_leader_epochs_mean": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "mal_leader_epochs_mean", "expected": round(float(r["mal_leader_epochs_mean"]), 1)},
            "diff_vs_a0": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "diff_vs_a0", "expected": round(float(r["diff_vs_a0"]), 2)},
            "diff_ci95_lo": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "diff_ci95_lo", "expected": round(float(r["diff_ci95_lo"]), 2)},
            "diff_ci95_hi": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "diff_ci95_hi", "expected": round(float(r["diff_ci95_hi"]), 2)},
            "paired_t": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "paired_t", "expected": round(float(r["paired_t"]), 2) if not pd.isna(r["paired_t"]) else None},
            "p_holm": {"csv_file": "data/security_ablation_summary.csv", "row": cfg, "col": "p_holm", "expected": round(float(r["p_holm"]), 5) if not pd.isna(r["p_holm"]) else None}
        }

    # Populate [Table abl_p2_sweep]
    p2_df = pd.read_csv(os.path.join(DATA_DIR, "security_p2_summary.csv"))
    for pct in [0.0, 10.0, 30.0, 40.0, 50.0]:
        f_val = pct / 100.0
        exp6 = (1.0 - (1.0 - f_val) ** 6) * 100.0
        exp1 = f_val * 100.0
        r_a3 = p2_df[(p2_df["config"] == "A3") & (p2_df["attack_pct"] == pct)].iloc[0]
        r_a0 = p2_df[(p2_df["config"] == "A0") & (p2_df["attack_pct"] == pct)].iloc[0]
        r_a8 = p2_df[(p2_df["config"] == "A8") & (p2_df["attack_pct"] == pct)].iloc[0]
        r_a1 = p2_df[(p2_df["config"] == "A1") & (p2_df["attack_pct"] == pct)].iloc[0]
        diff3 = r_a3["attack_pct_mean"] - exp6
        diff8 = r_a8["attack_pct_mean"] - exp1
        mapping["tables"]["[Table abl_p2_sweep]"]["rows"][f"{f_val:.2f}"] = {
            "expected_k6": {"csv_file": "data/security_p2_summary.csv", "row": f"f={f_val:.2f}", "col": "1-(1-f)^6", "expected": round(exp6, 2)},
            "a3_mean": {"csv_file": "data/security_p2_summary.csv", "row": "A3", "col": "attack_pct_mean", "expected": round(float(r_a3["attack_pct_mean"]), 2)},
            "a3_sd": {"csv_file": "data/security_p2_summary.csv", "row": "A3", "col": "attack_pct_sd", "expected": round(float(r_a3["attack_pct_sd"]), 2)},
            "a3_minus_exp": {"csv_file": "data/security_p2_summary.csv", "row": "A3", "col": "diff", "expected": round(float(diff3), 2)},
            "a0_mean": {"csv_file": "data/security_p2_summary.csv", "row": "A0", "col": "attack_pct_mean", "expected": round(float(r_a0["attack_pct_mean"]), 2)},
            "a0_sd": {"csv_file": "data/security_p2_summary.csv", "row": "A0", "col": "attack_pct_sd", "expected": round(float(r_a0["attack_pct_sd"]), 2)},
            "expected_k1": {"csv_file": "data/security_p2_summary.csv", "row": f"f={f_val:.2f}", "col": "1-(1-f)^1", "expected": round(exp1, 2)},
            "a8_mean": {"csv_file": "data/security_p2_summary.csv", "row": "A8", "col": "attack_pct_mean", "expected": round(float(r_a8["attack_pct_mean"]), 2)},
            "a8_sd": {"csv_file": "data/security_p2_summary.csv", "row": "A8", "col": "attack_pct_sd", "expected": round(float(r_a8["attack_pct_sd"]), 2)},
            "a8_minus_exp": {"csv_file": "data/security_p2_summary.csv", "row": "A8", "col": "diff", "expected": round(float(diff8), 2)},
            "a1_mean": {"csv_file": "data/security_p2_summary.csv", "row": "A1", "col": "attack_pct_mean", "expected": round(float(r_a1["attack_pct_mean"]), 2)},
            "a1_sd": {"csv_file": "data/security_p2_summary.csv", "row": "A1", "col": "attack_pct_sd", "expected": round(float(r_a1["attack_pct_sd"]), 2)}
        }

    # Populate [Table abl_participation]
    for cfg in ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8"]:
        r = mit_df.loc[cfg]
        mapping["tables"]["[Table abl_participation]"]["rows"][cfg] = {
            "mal_participation_mean": {"csv_file": "data/mitigation_metrics_summary.csv", "row": cfg, "col": "mal_participation_mean", "expected": round(float(r["mal_participation_mean"]), 2)},
            "mal_participation_sd": {"csv_file": "data/mitigation_metrics_summary.csv", "row": cfg, "col": "mal_participation_sd", "expected": round(float(r["mal_participation_sd"]), 2)},
            "mal_participation_ci_lo": {"csv_file": "data/mitigation_metrics_summary.csv", "row": cfg, "col": "mal_participation_ci_lo", "expected": round(float(r["mal_participation_ci_lo"]), 2)},
            "mal_participation_ci_hi": {"csv_file": "data/mitigation_metrics_summary.csv", "row": cfg, "col": "mal_participation_ci_hi", "expected": round(float(r["mal_participation_ci_hi"]), 2)},
            "honest_penalty_mean": {"csv_file": "data/mitigation_metrics_summary.csv", "row": cfg, "col": "honest_penalty_mean", "expected": 0.0}
        }

    # Populate [Table abl_overhead]
    comp_sum = time_df["mean_time_ms"].sum()
    for comp in ["ML Scoring", "Shard Assignment", "Leader Election", "Mitigation Evaluation", "EWMA Smoothing"]:
        r = time_df.loc[comp]
        m = float(r["mean_time_ms"])
        mapping["tables"]["[Table abl_overhead]"]["rows"][comp] = {
            "mean_time_ms": {"csv_file": "data/component_timing_summary.csv", "row": comp, "col": "mean_time_ms", "expected": float(f"{m:.4g}")},
            "time_ci95_lo": {"csv_file": "data/component_timing_summary.csv", "row": comp, "col": "time_ci95_lo", "expected": float(f"{float(r['time_ci95_lo']):.4g}")},
            "time_ci95_hi": {"csv_file": "data/component_timing_summary.csv", "row": comp, "col": "time_ci95_hi", "expected": float(f"{float(r['time_ci95_hi']):.4g}")},
            "share_of_compute_pct": {"csv_file": "data/component_timing_summary.csv", "row": comp, "col": "mean_time_ms / sum", "expected": float(f"{(m / comp_sum) * 100.0:.4g}")}
        }

    # Populate [Table abl_canonical_decomp] (all 20 rows)
    for nodes_val in decomp_df.index:
        r = decomp_df.loc[nodes_val]
        mapping["tables"]["[Table abl_canonical_decomp]"]["rows"][str(nodes_val)] = {
            "nodes": {"csv_file": "data/canonical_decomposition.csv", "row": str(nodes_val), "col": "nodes", "expected": int(nodes_val)},
            "shards": {"csv_file": "data/canonical_decomposition.csv", "row": str(nodes_val), "col": "shards", "expected": int(r["shards"])},
            "proposed_tps": {"csv_file": "data/canonical_decomposition.csv", "row": str(nodes_val), "col": "proposed_tps", "expected": int(r["proposed_tps"])},
            "pow_tps": {"csv_file": "data/canonical_decomposition.csv", "row": str(nodes_val), "col": "pow_tps", "expected": int(r["pow_tps"])},
            "proposed_tps_per_shard": {"csv_file": "data/canonical_decomposition.csv", "row": str(nodes_val), "col": "proposed_tps_per_shard", "expected": round(float(r["proposed_tps_per_shard"]), 1)},
            "proposed_to_pow_tps_ratio": {"csv_file": "data/canonical_decomposition.csv", "row": str(nodes_val), "col": "proposed_to_pow_tps_ratio", "expected": round(float(r["proposed_to_pow_tps_ratio"]), 3)},
            "latency_reduction": {"csv_file": "data/canonical_decomposition.csv", "row": str(nodes_val), "col": "latency_reduction", "expected": round(float(r["latency_reduction"]) * 100.0, 2)}
        }

    # Populate detection tables
    model_labels = {
        "Isolation Forest (IF alone)": "IF_only",
        "Random Forest (RF alone)": "RF_only",
        "RF + IF (Simple Average)": "RF_IF_average",
        "Stacked Ensemble (Full)": "Stacked_Full"
    }
    det_agg = det_df.groupby("model").agg({"accuracy": ["mean", "std"], "precision": ["mean", "std"], "recall": ["mean", "std"], "f1": ["mean", "std"], "auc": ["mean", "std"]})
    for m_label, m_key in model_labels.items():
        mapping["tables"]["[Table app_det_primary]"]["rows"][m_label] = {
            "accuracy_mean": {"csv_file": "data/detection_ablation.csv", "row": m_key, "col": "accuracy_mean", "expected": round(float(det_agg.loc[m_key, ("accuracy", "mean")]), 2)},
            "precision_mean": {"csv_file": "data/detection_ablation.csv", "row": m_key, "col": "precision_mean", "expected": round(float(det_agg.loc[m_key, ("precision", "mean")]), 2)},
            "recall_mean": {"csv_file": "data/detection_ablation.csv", "row": m_key, "col": "recall_mean", "expected": round(float(det_agg.loc[m_key, ("recall", "mean")]), 2)},
            "f1_mean": {"csv_file": "data/detection_ablation.csv", "row": m_key, "col": "f1_mean", "expected": round(float(det_agg.loc[m_key, ("f1", "mean")]), 2)},
            "auc_mean": {"csv_file": "data/detection_ablation.csv", "row": m_key, "col": "auc_mean", "expected": round(float(det_agg.loc[m_key, ("auc", "mean")]), 4)}
        }

    diff_keys = {
        "Stacked minus RF alone": "Stacked_Full minus RF_only",
        "Stacked minus IF alone": "Stacked_Full minus IF_only",
        "Stacked minus RF+IF Average": "Stacked_Full minus RF_IF_average"
    }

    for comp, comp_key in diff_keys.items():
        r = det_diff.loc[comp_key]
        mapping["tables"]["[Table app_det_primary_diff]"]["rows"][comp] = {
            "f1_diff_mean": {"csv_file": "data/detection_paired_differences.csv", "row": comp_key, "col": "f1_diff_mean", "expected": round(float(r["f1_diff_mean"]), 3)},
            "f1_diff_sd": {"csv_file": "data/detection_paired_differences.csv", "row": comp_key, "col": "f1_diff_sd", "expected": round(float(r["f1_diff_sd"]), 3)},
            "f1_paired_t": {"csv_file": "data/detection_paired_differences.csv", "row": comp_key, "col": "f1_paired_t", "expected": round(float(r["f1_paired_t"]), 3)},
            "f1_p_val": {"csv_file": "data/detection_paired_differences.csv", "row": comp_key, "col": "f1_p_val", "expected": round(float(r["f1_p_val"]), 5)},
            "auc_diff_mean": {"csv_file": "data/detection_paired_differences.csv", "row": comp_key, "col": "auc_diff_mean", "expected": round(float(r["auc_diff_mean"]), 4)},
            "auc_diff_sd": {"csv_file": "data/detection_paired_differences.csv", "row": comp_key, "col": "auc_diff_sd", "expected": round(float(r["auc_diff_sd"]), 4)},
            "auc_paired_t": {"csv_file": "data/detection_paired_differences.csv", "row": comp_key, "col": "auc_paired_t", "expected": round(float(r["auc_paired_t"]), 3)},
            "auc_p_val": {"csv_file": "data/detection_paired_differences.csv", "row": comp_key, "col": "auc_p_val", "expected": round(float(r["auc_p_val"]), 5)}
        }

    hard_agg = hard_df.groupby("model").agg({"accuracy": ["mean", "std"], "precision": ["mean", "std"], "recall": ["mean", "std"], "f1": ["mean", "std"], "auc": ["mean", "std"]})
    for m_label, m_key in model_labels.items():
        mapping["tables"]["[Table app_det_hard]"]["rows"][m_label] = {
            "accuracy_mean": {"csv_file": "data/detection_hard_cv.csv", "row": m_key, "col": "accuracy_mean", "expected": round(float(hard_agg.loc[m_key, ("accuracy", "mean")]), 2)},
            "precision_mean": {"csv_file": "data/detection_hard_cv.csv", "row": m_key, "col": "precision_mean", "expected": round(float(hard_agg.loc[m_key, ("precision", "mean")]), 2)},
            "recall_mean": {"csv_file": "data/detection_hard_cv.csv", "row": m_key, "col": "recall_mean", "expected": round(float(hard_agg.loc[m_key, ("recall", "mean")]), 2)},
            "f1_mean": {"csv_file": "data/detection_hard_cv.csv", "row": m_key, "col": "f1_mean", "expected": round(float(hard_agg.loc[m_key, ("f1", "mean")]), 2)},
            "auc_mean": {"csv_file": "data/detection_hard_cv.csv", "row": m_key, "col": "auc_mean", "expected": round(float(hard_agg.loc[m_key, ("auc", "mean")]), 4)}
        }

    for comp, comp_key in diff_keys.items():
        r = hard_diff.loc[comp_key]
        mapping["tables"]["[Table app_det_hard_diff]"]["rows"][comp] = {
            "f1_diff_mean": {"csv_file": "data/detection_hard_paired_differences.csv", "row": comp_key, "col": "f1_diff_mean", "expected": round(float(r["f1_diff_mean"]), 3)},
            "f1_diff_sd": {"csv_file": "data/detection_hard_paired_differences.csv", "row": comp_key, "col": "f1_diff_sd", "expected": round(float(r["f1_diff_sd"]), 3)},
            "f1_paired_t": {"csv_file": "data/detection_hard_paired_differences.csv", "row": comp_key, "col": "f1_paired_t", "expected": round(float(r["f1_paired_t"]), 3)},
            "f1_p_val": {"csv_file": "data/detection_hard_paired_differences.csv", "row": comp_key, "col": "f1_p_val", "expected": round(float(r["f1_p_val"]), 5)},
            "auc_diff_mean": {"csv_file": "data/detection_hard_paired_differences.csv", "row": comp_key, "col": "auc_diff_mean", "expected": round(float(r["auc_diff_mean"]), 4)},
            "auc_diff_sd": {"csv_file": "data/detection_hard_paired_differences.csv", "row": comp_key, "col": "auc_diff_sd", "expected": round(float(r["auc_diff_sd"]), 4)},
            "auc_paired_t": {"csv_file": "data/detection_hard_paired_differences.csv", "row": comp_key, "col": "auc_paired_t", "expected": round(float(r["auc_paired_t"]), 3)},
            "auc_p_val": {"csv_file": "data/detection_hard_paired_differences.csv", "row": comp_key, "col": "auc_p_val", "expected": round(float(r["auc_p_val"]), 5)}
        }

    out_path = os.path.join(DATA_DIR, "table_sources.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    print(f"table_sources.json successfully generated at {out_path} with {len(mapping['tables'])} table definitions.")

if __name__ == "__main__":
    build_mapping()
