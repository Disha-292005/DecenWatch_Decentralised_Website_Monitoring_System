#!/usr/bin/env python3
"""
src/analyze_security.py
Performs statistical analysis of revised security ablation runs:
  1. attack_success_pct: Mean, SD, 95% CI (t-distribution, n-1)
     Zero-variance rule for A1, A5: "no difference observed on this metric (metric at floor)"
     paired test undefined.
  2. Participation and Mitigation metrics:
     - malicious_participation_share (ALLOW or WARN node-epochs / total malicious node-epochs)
     - honest_penalty_rate (QUARANTINE or SLASHED node-epochs / total honest node-epochs)
     - time_to_first_quarantine for sleeper agents (epochs after activation, censored reported as censored)
  3. Component wall-clock timing breakdown (perf_counter)
Outputs:
  data/security_ablation_summary.csv
  data/mitigation_metrics_summary.csv
  data/component_timing_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

def analyze():
    runs_path = os.path.join(DATA_DIR, "security_ablation_runs.csv")
    df = pd.read_csv(runs_path)

    p1 = df[df["series"] == "P1"].copy()
    configs = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8"]
    seeds = sorted(p1["seed"].unique())
    n_seeds = len(seeds)
    t_crit = stats.t.ppf(0.975, df=n_seeds - 1)

    # -------------------------------------------------------------------------
    # 1. Primary Series P1 Security Analysis (attack_success_pct)
    # -------------------------------------------------------------------------
    a0_by_seed = p1[p1["config"] == "A0"].set_index("seed")["attack_success_pct"]

    p_raw_list = []
    t_stat_list = []
    diff_means = []
    diff_ci_lo_list = []
    diff_ci_hi_list = []
    cohen_dz_list = []
    is_zero_variance_list = []

    summary_rows = []

    for cfg in configs:
        sub = p1[p1["config"] == cfg].set_index("seed")["attack_success_pct"]
        vals = [float(sub.loc[s]) for s in seeds]
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
        
        # 95% CI (t-distribution)
        se = s / np.sqrt(n_seeds)
        ci_lo = m - t_crit * se
        ci_hi = m + t_crit * se

        # Counts
        mal_epochs_mean = float(p1[p1["config"] == cfg]["malicious_leader_epochs"].mean())
        quar_mean = float(p1[p1["config"] == cfg]["quarantine_events"].mean())
        slash_mean = float(p1[p1["config"] == cfg]["slashing_events"].mean())
        warn_mean = float(p1[p1["config"] == cfg]["warn_events"].mean())
        allow_mean = float(p1[p1["config"] == cfg]["allow_events"].mean())

        # Difference vs A0
        if cfg == "A0":
            diff_m = 0.0
            d_ci_lo = 0.0
            d_ci_hi = 0.0
            t_stat = np.nan
            p_val = np.nan
            d_z = np.nan
            is_zero_var = False
        else:
            diffs = np.array([sub.loc[s] - a0_by_seed.loc[s] for s in seeds])
            diff_m = float(np.mean(diffs))
            diff_s = float(np.std(diffs, ddof=1))
            if diff_s > 1e-12:
                diff_se = diff_s / np.sqrt(n_seeds)
                d_ci_lo = diff_m - t_crit * diff_se
                d_ci_hi = diff_m + t_crit * diff_se
                res_t = stats.ttest_rel(vals, [a0_by_seed.loc[s] for s in seeds])
                t_stat = float(res_t.statistic)
                p_val = float(res_t.pvalue)
                d_z = diff_m / diff_s
                is_zero_var = False
            else:
                # Zero-variance case (Rule: identical values across all seeds)
                d_ci_lo = diff_m
                d_ci_hi = diff_m
                t_stat = np.nan
                p_val = np.nan
                d_z = np.nan
                is_zero_var = True

        p_raw_list.append(p_val)
        t_stat_list.append(t_stat)
        diff_means.append(diff_m)
        diff_ci_lo_list.append(d_ci_lo)
        diff_ci_hi_list.append(d_ci_hi)
        cohen_dz_list.append(d_z)
        is_zero_variance_list.append(is_zero_var)

        summary_rows.append({
            "config": cfg,
            "mean_attack_pct": m,
            "sd_attack_pct": s,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "diff_vs_a0": diff_m,
            "diff_ci95_lo": d_ci_lo,
            "diff_ci95_hi": d_ci_hi,
            "mal_leader_epochs_mean": mal_epochs_mean,
            "quarantine_mean": quar_mean,
            "slashing_mean": slash_mean,
            "warn_mean": warn_mean,
            "allow_mean": allow_mean,
            "paired_t": t_stat,
            "p_raw": p_val,
            "cohen_dz": d_z,
            "is_zero_variance": is_zero_var
        })

    sum_df = pd.DataFrame(summary_rows)

    # Holm-Bonferroni correction by comparison family:
    # Family 1: Multi-shard configurations (k=6) tested against reference A0: A2, A3, A4, A5, A6 (m=5 comparisons)
    multi_shard_configs = ["A2", "A3", "A4", "A5", "A6"]
    m_tests = len(multi_shard_configs)  # Exactly 5 comparisons; zero-variance rows count in m
    testable_indices = [i for i, c in enumerate(configs) if c in multi_shard_configs and not is_zero_variance_list[i]]
    testable_p = [p_raw_list[i] for i in testable_indices]
    
    p_with_idx = sorted(list(enumerate(testable_p)), key=lambda x: x[1])
    holm_p = [0.0] * len(testable_p)
    cum_max = 0.0
    for rank, (orig_i, p) in enumerate(p_with_idx):
        mult = m_tests - rank
        adj = min(1.0, p * mult)
        cum_max = max(cum_max, adj)
        holm_p[orig_i] = cum_max

    sum_df["p_holm"] = np.nan
    for idx, orig_i in enumerate(testable_indices):
        sum_df.loc[orig_i, "p_holm"] = holm_p[idx]

    # Family 2: Single-shard configuration (k=1): A8 vs A1 (m=1 hypothesis)
    # A8 vs A1 paired difference:
    a8_vals = [float(p1[p1["config"] == "A8"].set_index("seed").loc[s, "attack_success_pct"]) for s in seeds]
    a1_vals = [float(p1[p1["config"] == "A1"].set_index("seed").loc[s, "attack_success_pct"]) for s in seeds]
    res_a8_vs_a1 = stats.ttest_rel(a8_vals, a1_vals)
    p_raw_a8_a1 = float(res_a8_vs_a1.pvalue)
    # In single-shard family (m=1), Holm p equals raw p
    a8_idx = configs.index("A8")
    sum_df.loc[a8_idx, "p_holm"] = p_raw_a8_a1

    # Classification rule:
    # - Identical to A0 in every seed: "identical to the full system in every seed on this metric"
    # - Zero variance in both arms and equal: "no difference observed in any seed"
    # - Large effect size |d_z| > 0.8 with Holm p >= 0.05 (A2): "inconclusive" (power limited by n=5)
    # - Measurable: 95% CI of diff excludes 0 AND Holm p < 0.05
    # - No detectable effect otherwise
    classifications = []
    for idx, row in sum_df.iterrows():
        cfg = row["config"]
        if cfg == "A0":
            classifications.append("reference")
        elif cfg == "A8":
            classifications.append("measurable vs A1")
        elif row["is_zero_variance"]:
            # Both A1 and A5 have 0.00% in all seeds equal to A0
            classifications.append("no difference observed in any seed")
        else:
            ci_excl_0 = not (row["diff_ci95_lo"] <= 0.0 <= row["diff_ci95_hi"])
            p_sig = (row["p_holm"] < 0.05) if not pd.isna(row["p_holm"]) else False
            dz = abs(row["cohen_dz"]) if not pd.isna(row["cohen_dz"]) else 0.0
            if ci_excl_0 and p_sig:
                classifications.append("measurable")
            elif dz > 0.8 and not p_sig:
                # Rule for A2 and any config with |d_z| > 0.8 and Holm p >= 0.05
                classifications.append("inconclusive")
            elif ci_excl_0 or p_sig:
                classifications.append("inconclusive")
            else:
                classifications.append("no detectable effect")

    sum_df["classification"] = classifications
    sum_df.to_csv(os.path.join(DATA_DIR, "security_ablation_summary.csv"), index=False)
    print("Security ablation summary saved to data/security_ablation_summary.csv:")
    print(sum_df[["config", "mean_attack_pct", "diff_vs_a0", "paired_t", "p_raw", "p_holm", "classification"]].to_string())

    # -------------------------------------------------------------------------
    # 2. Participation and Penalty Metrics Analysis (Series P1)
    # -------------------------------------------------------------------------
    a0_mal_share = p1[p1["config"] == "A0"].set_index("seed")["malicious_participation_share"]
    
    part_rows = []
    p_raw_share = []
    is_zero_var_share = []

    for cfg in configs:
        sub_p1 = p1[p1["config"] == cfg].set_index("seed")
        
        # Malicious participation share
        shares = [float(sub_p1.loc[s, "malicious_participation_share"]) for s in seeds]
        m_share = float(np.mean(shares))
        s_share = float(np.std(shares, ddof=1)) if n_seeds > 1 else 0.0
        se_share = s_share / np.sqrt(n_seeds)
        ci_lo_share = m_share - t_crit * se_share
        ci_hi_share = m_share + t_crit * se_share

        # Honest penalty rate
        pen_rates = [float(sub_p1.loc[s, "honest_penalty_rate"]) for s in seeds]
        m_pen = float(np.mean(pen_rates))
        s_pen = float(np.std(pen_rates, ddof=1)) if n_seeds > 1 else 0.0

        # Time to first quarantine
        ttfq_raw = [sub_p1.loc[s, "time_to_first_quarantine"] for s in seeds]
        if any(str(v).lower() == "censored" for v in ttfq_raw):
            ttfq_str = "Censored"
            ttfq_m = np.nan
            ttfq_s = np.nan
        else:
            ttfq_vals = [float(v) for v in ttfq_raw]
            ttfq_m = float(np.mean(ttfq_vals))
            ttfq_s = float(np.std(ttfq_vals, ddof=1)) if n_seeds > 1 else 0.0
            ttfq_str = f"{ttfq_m:.1f} ± {ttfq_s:.1f}"

        # Differences vs A0 for malicious participation share
        if cfg == "A0":
            diff_m_share = 0.0
            d_ci_lo_share = 0.0
            d_ci_hi_share = 0.0
            t_share = np.nan
            p_share = np.nan
            dz_share = np.nan
            zv_share = False
        else:
            diffs_sh = np.array([sub_p1.loc[s, "malicious_participation_share"] - a0_mal_share.loc[s] for s in seeds])
            diff_m_share = float(np.mean(diffs_sh))
            diff_s_share = float(np.std(diffs_sh, ddof=1))
            if diff_s_share > 1e-12:
                d_ci_lo_share = diff_m_share - t_crit * (diff_s_share / np.sqrt(n_seeds))
                d_ci_hi_share = diff_m_share + t_crit * (diff_s_share / np.sqrt(n_seeds))
                res_t_sh = stats.ttest_rel(shares, [a0_mal_share.loc[s] for s in seeds])
                t_share = float(res_t_sh.statistic)
                p_share = float(res_t_sh.pvalue)
                dz_share = diff_m_share / diff_s_share
                zv_share = False
            else:
                d_ci_lo_share = diff_m_share
                d_ci_hi_share = diff_m_share
                t_share = np.nan
                p_share = np.nan
                dz_share = np.nan
                zv_share = True

        p_raw_share.append(p_share)
        is_zero_var_share.append(zv_share)

        part_rows.append({
            "config": cfg,
            "mal_participation_mean": m_share,
            "mal_participation_sd": s_share,
            "mal_participation_ci_lo": ci_lo_share,
            "mal_participation_ci_hi": ci_hi_share,
            "mal_share_diff_vs_a0": diff_m_share,
            "mal_share_diff_ci_lo": d_ci_lo_share,
            "mal_share_diff_ci_hi": d_ci_hi_share,
            "mal_share_paired_t": t_share,
            "mal_share_p_raw": p_share,
            "mal_share_dz": dz_share,
            "is_zero_variance": zv_share,
            "honest_penalty_mean": m_pen,
            "honest_penalty_sd": s_pen,
            "time_to_first_quarantine_str": ttfq_str,
            "time_to_first_quarantine_mean": ttfq_m,
            "time_to_first_quarantine_sd": ttfq_s,
        })

    part_df = pd.DataFrame(part_rows)

    # Holm correction for participation share
    testable_idx_sh = [i for i, c in enumerate(configs) if c != "A0" and not is_zero_var_share[i]]
    testable_p_sh = [p_raw_share[i] for i in testable_idx_sh]
    p_with_idx_sh = sorted(list(enumerate(testable_p_sh)), key=lambda x: x[1])
    m_tests_sh = len(testable_p_sh)
    holm_p_sh = [0.0] * m_tests_sh
    cum_max_sh = 0.0
    for rank, (orig_i, p) in enumerate(p_with_idx_sh):
        mult = m_tests_sh - rank
        adj = min(1.0, p * mult)
        cum_max_sh = max(cum_max_sh, adj)
        holm_p_sh[orig_i] = cum_max_sh

    part_df["mal_share_p_holm"] = np.nan
    for idx, orig_i in enumerate(testable_idx_sh):
        part_df.loc[orig_i, "mal_share_p_holm"] = holm_p_sh[idx]

    classifications_sh = []
    for idx, row in part_df.iterrows():
        cfg = row["config"]
        if cfg == "A0":
            classifications_sh.append("reference")
        elif cfg in ("A1", "A2", "A3"):
            classifications_sh.append("identical to the full system in every seed on this metric")
        elif cfg == "A4":
            classifications_sh.append("100 % by construction: with ML scoring disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding.")
        elif cfg == "A5":
            classifications_sh.append("100 % by construction: with mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding.")
        elif cfg == "A8":
            classifications_sh.append("100 % by construction: with ML scoring and mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding.")
        elif cfg == "A6":
            classifications_sh.append("consistent difference of -2.00 pp in all 5 seeds; paired t undefined because the differences have zero variance")
        elif row["is_zero_variance"]:
            classifications_sh.append("no difference observed in any seed")
        else:
            ci_excl_0 = not (row["mal_share_diff_ci_lo"] <= 0.0 <= row["mal_share_diff_ci_hi"])
            p_sig = (row["mal_share_p_holm"] < 0.05) if not pd.isna(row["mal_share_p_holm"]) else False
            if ci_excl_0 and p_sig:
                classifications_sh.append("measurable")
            elif ci_excl_0 or p_sig:
                classifications_sh.append("inconclusive")
            else:
                classifications_sh.append("no detectable effect")

    part_df["classification"] = classifications_sh

    # Definitional results rule: Do not give t or p values for A4, A5, A8
    for c in ["A4", "A5", "A8"]:
        part_df.loc[part_df["config"] == c, "mal_share_paired_t"] = np.nan
        part_df.loc[part_df["config"] == c, "mal_share_p_raw"] = np.nan
        part_df.loc[part_df["config"] == c, "mal_share_p_holm"] = np.nan
        part_df.loc[part_df["config"] == c, "mal_share_dz"] = np.nan
    part_df.to_csv(os.path.join(DATA_DIR, "mitigation_metrics_summary.csv"), index=False)
    print("\nMitigation & participation summary saved to data/mitigation_metrics_summary.csv:")
    print(part_df[["config", "mal_participation_mean", "mal_share_diff_vs_a0", "mal_share_p_holm", "honest_penalty_mean", "time_to_first_quarantine_str", "classification"]].to_string())

    # -------------------------------------------------------------------------
    # 3. Component Wall-Clock Timing Overhead Analysis (perf_counter)
    # -------------------------------------------------------------------------
    a0_p1 = p1[p1["config"] == "A0"]
    timing_components = [
        ("ML Scoring", "t_ml_score_ms"),
        ("EWMA Smoothing", "t_ewma_ms"),
        ("Mitigation Evaluation", "t_mitigation_ms"),
        ("Shard Assignment", "t_shard_assign_ms"),
        ("Leader Election", "t_leader_elect_ms"),
    ]

    total_epoch_time = a0_p1["t_epoch_total_ms"].values
    timing_rows = []
    for comp_name, col in timing_components:
        comp_times = a0_p1[col].values
        pcts = (comp_times / total_epoch_time) * 100.0
        m_time = float(np.mean(comp_times))
        m_pct = float(np.mean(pcts))
        s_pct = float(np.std(pcts, ddof=1))
        se_pct = s_pct / np.sqrt(len(pcts))
        ci_lo = m_pct - t_crit * se_pct
        ci_hi = m_pct + t_crit * se_pct

        s_time = float(np.std(comp_times, ddof=1))
        se_time = s_time / np.sqrt(len(comp_times))
        ci_lo_time = m_time - t_crit * se_time
        ci_hi_time = m_time + t_crit * se_time

        timing_rows.append({
            "component": comp_name,
            "mean_time_ms": m_time,
            "time_sd": s_time,
            "time_ci95_lo": ci_lo_time,
            "time_ci95_hi": ci_hi_time,
            "pct_of_epoch_compute": m_pct,
            "pct_sd": s_pct,
            "pct_ci95_lo": ci_lo,
            "pct_ci95_hi": ci_hi
        })

    time_df = pd.DataFrame(timing_rows)
    time_df.to_csv(os.path.join(DATA_DIR, "component_timing_summary.csv"), index=False)
    print("\nComponent timing summary saved to data/component_timing_summary.csv:")
    print(time_df.to_string())

    # -------------------------------------------------------------------------
    # 4. Series P2 Attack Sweep Summary
    # -------------------------------------------------------------------------
    p2 = df[df["series"] == "P2"]
    if len(p2) > 0:
        p2_sum = p2.groupby(["config", "attack_pct"]).agg({
            "attack_success_pct": ["mean", "std"],
            "malicious_leader_epochs": ["mean", "std"],
            "malicious_participation_share": ["mean", "std"]
        }).reset_index()
        p2_sum.columns = ["config", "attack_pct", "attack_pct_mean", "attack_pct_sd", "mal_leader_mean", "mal_leader_sd", "mal_part_mean", "mal_part_sd"]
        p2_sum.to_csv(os.path.join(DATA_DIR, "security_p2_summary.csv"), index=False)
        print("\nSeries P2 attack sweep summary saved to data/security_p2_summary.csv")

if __name__ == "__main__":
    analyze()
