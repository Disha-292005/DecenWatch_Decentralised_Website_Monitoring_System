#!/usr/bin/env python3
"""
src/analyze_detection.py
Analyzes detection ablation results:
Computes mean, SD, and paired per-fold differences (Stacked minus each model)
for F1 and AUC with 95% CI over folds (n=5).
"""

import os
import pandas as pd
import numpy as np
import scipy.stats as stats

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def analyze_detection():
    path = os.path.join(DATA_DIR, "detection_ablation.csv")
    df = pd.read_csv(path)
    
    # Pivot by fold
    f1_pivot = df.pivot(index="fold", columns="model", values="f1")
    auc_pivot = df.pivot(index="fold", columns="model", values="auc")
    acc_pivot = df.pivot(index="fold", columns="model", values="accuracy")
    rec_pivot = df.pivot(index="fold", columns="model", values="recall")
    prec_pivot = df.pivot(index="fold", columns="model", values="precision")
    sleeper_pivot = df.pivot(index="fold", columns="model", values="recall_sleeper")
    
    models = ["RF_only", "IF_only", "RF_IF_average", "Stacked_Full"]
    summary = []
    
    for m in models:
        f1_vals = f1_pivot[m]
        auc_vals = auc_pivot[m]
        acc_vals = acc_pivot[m]
        rec_vals = rec_pivot[m]
        prec_vals = prec_pivot[m]
        slp_vals = sleeper_pivot[m]
        
        summary.append({
            "model": m,
            "acc_mean": acc_vals.mean(), "acc_sd": acc_vals.std(),
            "prec_mean": prec_vals.mean(), "prec_sd": prec_vals.std(),
            "rec_mean": rec_vals.mean(), "rec_sd": rec_vals.std(),
            "f1_mean": f1_vals.mean(), "f1_sd": f1_vals.std(),
            "auc_mean": auc_vals.mean(), "auc_sd": auc_vals.std(),
            "sleeper_mean": slp_vals.mean(), "sleeper_sd": slp_vals.std(),
        })
        
    df_sum = pd.DataFrame(summary)
    print("=== SUMMARY METRICS ===")
    print(df_sum.to_string())
    
    # Paired differences: Stacked minus each other model
    diff_results = []
    t_crit = stats.t.ppf(0.975, df=4)
    
    for other in ["RF_only", "IF_only", "RF_IF_average"]:
        # F1 difference
        diff_f1 = f1_pivot["Stacked_Full"] - f1_pivot[other]
        mean_diff_f1 = diff_f1.mean()
        sd_diff_f1 = diff_f1.std(ddof=1)
        se_diff_f1 = sd_diff_f1 / np.sqrt(5)
        ci_lo_f1 = mean_diff_f1 - t_crit * se_diff_f1
        ci_hi_f1 = mean_diff_f1 + t_crit * se_diff_f1
        t_stat_f1, p_val_f1 = stats.ttest_rel(f1_pivot["Stacked_Full"], f1_pivot[other])
        
        # AUC difference
        diff_auc = auc_pivot["Stacked_Full"] - auc_pivot[other]
        mean_diff_auc = diff_auc.mean()
        sd_diff_auc = diff_auc.std(ddof=1)
        se_diff_auc = sd_diff_auc / np.sqrt(5)
        ci_lo_auc = mean_diff_auc - t_crit * se_diff_auc
        ci_hi_auc = mean_diff_auc + t_crit * se_diff_auc
        t_stat_auc, p_val_auc = stats.ttest_rel(auc_pivot["Stacked_Full"], auc_pivot[other])
        
        diff_results.append({
            "comparison": f"Stacked_Full minus {other}",
            "f1_diff_mean": mean_diff_f1,
            "f1_diff_sd": sd_diff_f1,
            "f1_diff_ci_lo": ci_lo_f1,
            "f1_diff_ci_hi": ci_hi_f1,
            "f1_paired_t": t_stat_f1,
            "f1_p_val": p_val_f1,
            "auc_diff_mean": mean_diff_auc,
            "auc_diff_sd": sd_diff_auc,
            "auc_diff_ci_lo": ci_lo_auc,
            "auc_diff_ci_hi": ci_hi_auc,
            "auc_paired_t": t_stat_auc,
            "auc_p_val": p_val_auc
        })
        
    df_diff = pd.DataFrame(diff_results)
    print("\n=== PAIRED DIFFERENCES (STACKED MINUS MODEL) ===")
    print(df_diff.to_string())
    
    out_path = os.path.join(DATA_DIR, "detection_paired_differences.csv")
    df_diff.to_csv(out_path, index=False)
    sum_out_path = os.path.join(DATA_DIR, "detection_summary.csv")
    df_sum.to_csv(sum_out_path, index=False)
    print(f"\nSaved paired differences to {out_path} and summary to {sum_out_path}")

if __name__ == "__main__":
    analyze_detection()
