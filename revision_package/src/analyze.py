#!/usr/bin/env python3
"""
src/analyze.py
Statistical analysis of ablation runs (P1, P2, P3, P4).
Computes:
  - Mean, SD, 95% CI (t-distribution, n-1) for throughput and consensus latency.
  - Percent of Full (Ratio of Means, Full = 100%) with 95% bootstrap CI (10,000 resamples).
  - Throughput Loss % = (Full - Config) / Full * 100
  - Latency Increase % = (Config - Full) / Full * 100
  - Paired t-test (p-value, t-stat), Cohen's d_z, Holm-Bonferroni adjusted p-values.
  - Wilcoxon signed-rank test.
  - Classification phrase based on whether 95% bootstrap CI of contribution excludes 0.

Outputs: data/ablation_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

def compute_bootstrap_ci(data_cfg, data_full, n_resamples=10000, seed=42):
    """Computes 95% bootstrap confidence interval for ratio of means (Config / Full * 100)."""
    rng = np.random.RandomState(seed)
    n = len(data_cfg)
    ratios = []
    losses = []
    lat_increases = []

    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        mean_cfg = np.mean(data_cfg[idx])
        mean_full = np.mean(data_full[idx])
        ratio = (mean_cfg / mean_full) * 100.0 if mean_full > 0 else 100.0
        loss = ((mean_full - mean_cfg) / mean_full) * 100.0 if mean_full > 0 else 0.0
        lat_inc = ((mean_cfg - mean_full) / mean_full) * 100.0 if mean_full > 0 else 0.0
        ratios.append(ratio)
        losses.append(loss)
        lat_increases.append(lat_inc)

    ci_ratio_lo, ci_ratio_hi = np.percentile(ratios, [2.5, 97.5])
    ci_loss_lo, ci_loss_hi = np.percentile(losses, [2.5, 97.5])
    ci_lat_inc_lo, ci_lat_inc_hi = np.percentile(lat_increases, [2.5, 97.5])

    return (ci_ratio_lo, ci_ratio_hi), (ci_loss_lo, ci_loss_hi), (ci_lat_inc_lo, ci_lat_inc_hi)

def analyze():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runs_path = os.path.join(base_dir, "data", "ablation_runs.csv")
    out_path = os.path.join(base_dir, "data", "ablation_summary.csv")

    df = pd.read_csv(runs_path)
    p1_df = df[df["series"] == "P1"].copy()

    # Full reference per seed
    full_runs = p1_df[p1_df["config"] == "A0"].sort_values("seed")
    full_tps = full_runs["throughput_value"].values
    full_lat = full_runs["consensus_latency_mean_ms"].values
    mean_full_tps = np.mean(full_tps)
    mean_full_lat = np.mean(full_lat)

    configs = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "L0", "L1", "L2", "L3"]
    summary_rows = []
    p_values_tps = []
    p_values_lat = []

    for cfg in configs:
        sub = p1_df[p1_df["config"] == cfg].sort_values("seed")
        if cfg == "A7" or sub.empty or sub["status"].iloc[0] == "NOT RUNNABLE":
            summary_rows.append({
                "series": "P1",
                "config": cfg,
                "n_seeds": 0,
                "status": "NOT RUNNABLE",
                "notes": "C-DYN: NOT IMPLEMENTED",
                "tps_mean": np.nan, "tps_sd": np.nan, "tps_ci95_lo": np.nan, "tps_ci95_hi": np.nan,
                "tps_pct_of_full": np.nan, "tps_pct_ci_lo": np.nan, "tps_pct_ci_hi": np.nan,
                "tps_loss_pct": np.nan, "tps_loss_ci_lo": np.nan, "tps_loss_ci_hi": np.nan,
                "lat_mean_ms": np.nan, "lat_sd_ms": np.nan, "lat_ci95_lo": np.nan, "lat_ci95_hi": np.nan,
                "lat_pct_of_full": np.nan, "lat_pct_ci_lo": np.nan, "lat_pct_ci_hi": np.nan,
                "lat_increase_pct": np.nan, "lat_increase_ci_lo": np.nan, "lat_increase_ci_hi": np.nan,
                "paired_t_tps": np.nan, "p_raw_tps": np.nan, "p_holm_tps": np.nan, "cohen_dz_tps": np.nan,
                "paired_t_lat": np.nan, "p_raw_lat": np.nan, "p_holm_lat": np.nan, "cohen_dz_lat": np.nan,
                "wilcoxon_p_tps": np.nan, "wilcoxon_p_lat": np.nan,
                "attack_success_mean": np.nan,
                "classification_tps": "NOT RUNNABLE",
                "classification_lat": "NOT RUNNABLE"
            })
            continue

        n_seeds = len(sub)
        tps_vals = sub["throughput_value"].values
        lat_vals = sub["consensus_latency_mean_ms"].values
        atk_vals = sub["attack_success_pct"].values

        # Absolute metrics
        tps_mean, tps_sd = np.mean(tps_vals), np.std(tps_vals, ddof=1)
        lat_mean, lat_sd = np.mean(lat_vals), np.std(lat_vals, ddof=1)
        t_crit = stats.t.ppf(0.975, df=n_seeds-1)

        tps_ci95_lo, tps_ci95_hi = tps_mean - t_crit * (tps_sd / np.sqrt(n_seeds)), tps_mean + t_crit * (tps_sd / np.sqrt(n_seeds))
        lat_ci95_lo, lat_ci95_hi = lat_mean - t_crit * (lat_sd / np.sqrt(n_seeds)), lat_mean + t_crit * (lat_sd / np.sqrt(n_seeds))

        # Percent of Full & contributions
        tps_pct = (tps_mean / mean_full_tps) * 100.0
        lat_pct = (lat_mean / mean_full_lat) * 100.0
        tps_loss = ((mean_full_tps - tps_mean) / mean_full_tps) * 100.0
        lat_inc = ((lat_mean - mean_full_lat) / mean_full_lat) * 100.0

        # Bootstrap CIs (seed-paired)
        (tps_pct_lo, tps_pct_hi), (tps_loss_lo, tps_loss_hi), _ = compute_bootstrap_ci(tps_vals, full_tps)
        (lat_pct_lo, lat_pct_hi), _, (lat_inc_lo, lat_inc_hi) = compute_bootstrap_ci(lat_vals, full_lat)

        # Statistical tests against Full
        diff_tps = tps_vals - full_tps
        diff_lat = lat_vals - full_lat

        if cfg == "A0":
            t_stat_tps, p_val_tps = 0.0, 1.0
            t_stat_lat, p_val_lat = 0.0, 1.0
            dz_tps, dz_lat = 0.0, 0.0
            wilc_tps, wilc_lat = 1.0, 1.0
        else:
            t_res_tps = stats.ttest_rel(tps_vals, full_tps)
            t_res_lat = stats.ttest_rel(lat_vals, full_lat)
            t_stat_tps, p_val_tps = t_res_tps.statistic, t_res_tps.pvalue
            t_stat_lat, p_val_lat = t_res_lat.statistic, t_res_lat.pvalue
            dz_tps = np.mean(diff_tps) / (np.std(diff_tps, ddof=1) + 1e-12)
            dz_lat = np.mean(diff_lat) / (np.std(diff_lat, ddof=1) + 1e-12)

            # Wilcoxon signed rank
            try:
                wilc_tps = stats.wilcoxon(diff_tps).pvalue if np.any(diff_tps != 0) else 1.0
            except Exception:
                wilc_tps = 1.0
            try:
                wilc_lat = stats.wilcoxon(diff_lat).pvalue if np.any(diff_lat != 0) else 1.0
            except Exception:
                wilc_lat = 1.0

        p_values_tps.append((cfg, p_val_tps))
        p_values_lat.append((cfg, p_val_lat))

        # Classification rule
        class_tps = "a measurable effect under the controlled configuration" if (tps_loss_lo > 0 or tps_loss_hi < 0) and cfg != "A0" else ("reference" if cfg == "A0" else "no detectable effect at this sample size")
        class_lat = "a measurable effect under the controlled configuration" if (lat_inc_lo > 0 or lat_inc_hi < 0) and cfg != "A0" else ("reference" if cfg == "A0" else "no detectable effect at this sample size")

        summary_rows.append({
            "series": "P1",
            "config": cfg,
            "n_seeds": n_seeds,
            "status": "OK",
            "notes": "",
            "tps_mean": round(tps_mean, 2), "tps_sd": round(tps_sd, 2),
            "tps_ci95_lo": round(tps_ci95_lo, 2), "tps_ci95_hi": round(tps_ci95_hi, 2),
            "tps_pct_of_full": round(tps_pct, 2),
            "tps_pct_ci_lo": round(tps_pct_lo, 2), "tps_pct_ci_hi": round(tps_pct_hi, 2),
            "tps_loss_pct": round(tps_loss, 2),
            "tps_loss_ci_lo": round(tps_loss_lo, 2), "tps_loss_ci_hi": round(tps_loss_hi, 2),
            "lat_mean_ms": round(lat_mean, 2), "lat_sd_ms": round(lat_sd, 2),
            "lat_ci95_lo": round(lat_ci95_lo, 2), "lat_ci95_hi": round(lat_ci95_hi, 2),
            "lat_pct_of_full": round(lat_pct, 2),
            "lat_pct_ci_lo": round(lat_pct_lo, 2), "lat_pct_ci_hi": round(lat_pct_hi, 2),
            "lat_increase_pct": round(lat_inc, 2),
            "lat_increase_ci_lo": round(lat_inc_lo, 2), "lat_increase_ci_hi": round(lat_inc_hi, 2),
            "paired_t_tps": round(t_stat_tps, 3), "p_raw_tps": round(p_val_tps, 5), "cohen_dz_tps": round(dz_tps, 3),
            "paired_t_lat": round(t_stat_lat, 3), "p_raw_lat": round(p_val_lat, 5), "cohen_dz_lat": round(dz_lat, 3),
            "wilcoxon_p_tps": round(wilc_tps, 5), "wilcoxon_p_lat": round(wilc_lat, 5),
            "attack_success_mean": round(np.mean(atk_vals), 2),
            "classification_tps": class_tps,
            "classification_lat": class_lat
        })

    # Holm-Bonferroni correction across configs (excluding A0, A7)
    valid_p_tps = [p for c, p in p_values_tps if c not in ("A0", "A7")]
    valid_p_lat = [p for c, p in p_values_lat if c not in ("A0", "A7")]

    def holm_correct(p_list):
        n = len(p_list)
        sorted_indices = np.argsort(p_list)
        adj_p = np.zeros(n)
        for rank, idx in enumerate(sorted_indices):
            adj_p[idx] = min(1.0, p_list[idx] * (n - rank))
        # Ensure monotonicity
        for i in range(1, n):
            prev_idx = sorted_indices[i-1]
            curr_idx = sorted_indices[i]
            adj_p[curr_idx] = max(adj_p[curr_idx], adj_p[prev_idx])
        return adj_p

    adj_tps = holm_correct(valid_p_tps)
    adj_lat = holm_correct(valid_p_lat)

    idx_map = {c: i for i, (c, _) in enumerate([(c, p) for c, p in p_values_tps if c not in ("A0", "A7")])}
    for row in summary_rows:
        cfg = row["config"]
        if cfg in idx_map:
            i = idx_map[cfg]
            row["p_holm_tps"] = round(adj_tps[i], 5)
            row["p_holm_lat"] = round(adj_lat[i], 5)
        else:
            row["p_holm_tps"] = np.nan
            row["p_holm_lat"] = np.nan

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_path, index=False)
    print(f"Ablation summary statistics written to {out_path}")

    # Print Headline Ablation Table
    print("\n" + "="*80)
    print("HEADLINE ABLATION TABLE (P1: PERCENT-OF-FULL, FULL = 100%)")
    print("="*80)
    cols_show = ["config", "tps_pct_of_full", "tps_pct_ci_lo", "tps_pct_ci_hi",
                 "lat_pct_of_full", "lat_pct_ci_lo", "lat_pct_ci_hi", "attack_success_mean", "status"]
    print(summary_df[cols_show].to_string(index=False))
    print("="*80)

if __name__ == "__main__":
    analyze()
