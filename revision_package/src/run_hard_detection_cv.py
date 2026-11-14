#!/usr/bin/env python3
"""
src/run_hard_detection_cv.py
Runs Stratified 5-Fold Cross-Validation on the hard adversarial dataset (4,500 samples)
from ML_MINOR/generate_hard_dataset.py, comparing the same four models:
  1. RF only
  2. IF only
  3. RF + IF (average)
  4. Stacked (RF + IF + GB meta-learner)
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import scipy.stats as stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(ROOT)

from ML_MINOR.generate_hard_dataset import generate_hard_dataset, FEATURE_COLS

def run_hard_cv():
    data_dir = os.path.join(ROOT, "revision_package", "data")
    os.makedirs(data_dir, exist_ok=True)
    out_csv = os.path.join(data_dir, "detection_hard_cv.csv")
    diff_csv = os.path.join(data_dir, "detection_hard_paired_differences.csv")

    print("Generating hard dataset (3,000 honest, 1,500 malicious, seed=99)...")
    df = generate_hard_dataset(n_honest=3000, n_malicious=1500, seed=99)
    X = df[FEATURE_COLS].values
    y = df["is_malicious"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = ["RF_only", "IF_only", "RF_IF_average", "Stacked_Full"]
    records = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 1. RF
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train_scaled, y_train)
        rf_prob_train = rf.predict_proba(X_train_scaled)[:, 1]
        rf_prob_test = rf.predict_proba(X_test_scaled)[:, 1]

        # 2. IF
        iso = IsolationForest(contamination=0.333, random_state=42, n_jobs=-1)
        iso.fit(X_train_scaled)
        iso_score_train = -iso.decision_function(X_train_scaled)
        iso_score_test = -iso.decision_function(X_test_scaled)
        iso_norm_train = (iso_score_train - iso_score_train.min()) / (iso_score_train.max() - iso_score_train.min() + 1e-12)
        iso_norm_test = (iso_score_test - iso_score_train.min()) / (iso_score_train.max() - iso_score_train.min() + 1e-12)
        iso_norm_test = np.clip(iso_norm_test, 0.0, 1.0)

        # 3. Simple Average
        avg_prob_test = 0.5 * rf_prob_test + 0.5 * iso_norm_test

        # 4. Stacked Ensemble
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        meta_X_train = np.zeros((len(X_train), 2))
        for in_train, in_val in inner_skf.split(X_train, y_train):
            rf_in = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf_in.fit(X_train_scaled[in_train], y_train[in_train])
            meta_X_train[in_val, 0] = rf_in.predict_proba(X_train_scaled[in_val])[:, 1]

            iso_in = IsolationForest(contamination=0.333, random_state=42, n_jobs=-1)
            iso_in.fit(X_train_scaled[in_train])
            raw_s = -iso_in.decision_function(X_train_scaled[in_val])
            meta_X_train[in_val, 1] = np.clip((raw_s - raw_s.min()) / (raw_s.max() - raw_s.min() + 1e-12), 0, 1)

        gb_meta = GradientBoostingClassifier(n_estimators=50, random_state=42)
        gb_meta.fit(meta_X_train, y_train)

        meta_X_test = np.column_stack([rf_prob_test, iso_norm_test])
        stack_prob_test = gb_meta.predict_proba(meta_X_test)[:, 1]

        preds_dict = {
            "RF_only": rf_prob_test,
            "IF_only": iso_norm_test,
            "RF_IF_average": avg_prob_test,
            "Stacked_Full": stack_prob_test,
        }

        for model_name, probs in preds_dict.items():
            preds = (probs >= 0.5).astype(int)
            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            auc = roc_auc_score(y_test, probs)

            records.append({
                "fold": fold,
                "model": model_name,
                "accuracy": round(acc * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1": round(f1 * 100, 2),
                "auc": round(auc, 4),
            })

    results_df = pd.DataFrame(records)
    results_df.to_csv(out_csv, index=False)
    print(f"Saved hard CV to {out_csv}")

    f1_pivot = results_df.pivot(index="fold", columns="model", values="f1")
    auc_pivot = results_df.pivot(index="fold", columns="model", values="auc")
    t_crit = stats.t.ppf(0.975, df=4)

    diff_results = []
    for other in ["RF_only", "IF_only", "RF_IF_average"]:
        diff_f1 = f1_pivot["Stacked_Full"] - f1_pivot[other]
        mean_diff_f1 = diff_f1.mean()
        sd_diff_f1 = diff_f1.std(ddof=1)
        se_diff_f1 = sd_diff_f1 / np.sqrt(5)
        ci_lo_f1 = mean_diff_f1 - t_crit * se_diff_f1
        ci_hi_f1 = mean_diff_f1 + t_crit * se_diff_f1
        t_stat_f1, p_val_f1 = stats.ttest_rel(f1_pivot["Stacked_Full"], f1_pivot[other])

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

    diff_df = pd.DataFrame(diff_results)
    diff_df.to_csv(diff_csv, index=False)
    print("\nHard dataset summary:")
    summary = results_df.groupby("model").agg({
        "accuracy": ["mean", "std"],
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "f1": ["mean", "std"],
        "auc": ["mean", "std"]
    }).round(4)
    summary.to_csv(os.path.join(data_dir, "detection_hard_summary.csv"))
    print(summary)
    print("\nHard dataset paired differences:")
    print(diff_df.to_string())

if __name__ == "__main__":
    run_hard_cv()
