#!/usr/bin/env python3
"""
src/run_detection_ablation.py
Detection layer offline ablation (Series D):
Evaluates ML anomaly detection on the Chapter 5 dataset under Stratified 5-Fold Cross-Validation (seed 42).
Models compared:
  1. RF only
  2. IF only
  3. RF + IF (simple average)
  4. Stacked RF + IF + Gradient Boosting meta-learner (Full)

Outputs: data/detection_ablation.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(ROOT)

# Generate reproducible synthetic dataset as defined in generate_paper_results.py
def generate_dataset(n_honest=6000, n_malicious=2000, seed=42):
    rng = np.random.RandomState(seed)

    def honest_samples(n):
        return {
            "accuracy":             rng.beta(9, 1, n),
            "false_positive_rate":  rng.beta(1, 9, n),
            "false_negative_rate":  rng.beta(1, 9, n),
            "avg_rt_error":         rng.beta(1, 5, n),
            "max_rt_error":         rng.beta(1, 4, n),
            "peer_agreement_rate":  rng.beta(8, 2, n),
            "historical_accuracy":  rng.beta(9, 1, n),
            "accuracy_std_dev":     rng.beta(1, 9, n),
            "report_consistency":   rng.beta(8, 2, n),
            "sudden_change_score":  rng.beta(1, 8, n),
            "ssl_accuracy":         rng.beta(9, 1, n),
            "uptime_deviation":     rng.beta(1, 6, n),
            "rt_consistency":       rng.beta(8, 2, n),
            "is_malicious":         np.zeros(n, dtype=int),
            "subtype":              np.array(["honest"] * n),
        }

    def malicious_samples(n):
        n_obvious = int(n * 0.6)
        n_stealthy = int(n * 0.3)
        n_sleeper = n - n_obvious - n_stealthy

        obvious = {
            "accuracy":             rng.beta(2, 7, n_obvious),
            "false_positive_rate":  rng.beta(5, 2, n_obvious),
            "false_negative_rate":  rng.beta(5, 2, n_obvious),
            "avg_rt_error":         rng.beta(5, 2, n_obvious),
            "max_rt_error":         rng.beta(6, 2, n_obvious),
            "peer_agreement_rate":  rng.beta(2, 7, n_obvious),
            "historical_accuracy":  rng.beta(2, 6, n_obvious),
            "accuracy_std_dev":     rng.beta(5, 2, n_obvious),
            "report_consistency":   rng.beta(2, 7, n_obvious),
            "sudden_change_score":  rng.beta(6, 2, n_obvious),
            "ssl_accuracy":         rng.beta(2, 7, n_obvious),
            "uptime_deviation":     rng.beta(5, 2, n_obvious),
            "rt_consistency":       rng.beta(2, 7, n_obvious),
            "is_malicious":         np.ones(n_obvious, dtype=int),
            "subtype":              np.array(["obvious"] * n_obvious),
        }

        stealthy = {
            "accuracy":             rng.beta(7, 3, n_stealthy),
            "false_positive_rate":  rng.beta(2, 6, n_stealthy),
            "false_negative_rate":  rng.beta(2, 6, n_stealthy),
            "avg_rt_error":         rng.beta(3, 5, n_stealthy),
            "max_rt_error":         rng.beta(4, 4, n_stealthy),
            "peer_agreement_rate":  rng.beta(3, 6, n_stealthy),
            "historical_accuracy":  rng.beta(6, 3, n_stealthy),
            "accuracy_std_dev":     rng.beta(4, 4, n_stealthy),
            "report_consistency":   rng.beta(3, 6, n_stealthy),
            "sudden_change_score":  rng.beta(4, 4, n_stealthy),
            "ssl_accuracy":         rng.beta(7, 3, n_stealthy),
            "uptime_deviation":     rng.beta(3, 5, n_stealthy),
            "rt_consistency":       rng.beta(4, 5, n_stealthy),
            "is_malicious":         np.ones(n_stealthy, dtype=int),
            "subtype":              np.array(["stealthy"] * n_stealthy),
        }

        sleeper = {
            "accuracy":             rng.beta(8, 2, n_sleeper),
            "false_positive_rate":  rng.beta(2, 7, n_sleeper),
            "false_negative_rate":  rng.beta(2, 7, n_sleeper),
            "avg_rt_error":         rng.beta(2, 6, n_sleeper),
            "max_rt_error":         rng.beta(3, 5, n_sleeper),
            "peer_agreement_rate":  rng.beta(5, 4, n_sleeper),
            "historical_accuracy":  rng.beta(7, 2, n_sleeper),
            "accuracy_std_dev":     rng.beta(3, 5, n_sleeper),
            "report_consistency":   rng.beta(4, 5, n_sleeper),
            "sudden_change_score":  rng.beta(5, 3, n_sleeper),
            "ssl_accuracy":         rng.beta(8, 2, n_sleeper),
            "uptime_deviation":     rng.beta(2, 6, n_sleeper),
            "rt_consistency":       rng.beta(5, 4, n_sleeper),
            "is_malicious":         np.ones(n_sleeper, dtype=int),
            "subtype":              np.array(["sleeper"] * n_sleeper),
        }

        combined = {}
        for k in obvious:
            combined[k] = np.concatenate([obvious[k], stealthy[k], sleeper[k]])
        return combined

    h = honest_samples(n_honest)
    m = malicious_samples(n_malicious)

    df_h = pd.DataFrame(h)
    df_m = pd.DataFrame(m)
    df = pd.concat([df_h, df_m], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

def run_detection_ablation():
    print("Running Series D: Detection Layer Ablation (Stratified 5-Fold CV)...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, "data", "detection_ablation.csv")

    df = generate_dataset(n_honest=6000, n_malicious=2000, seed=42)
    feature_cols = [c for c in df.columns if c not in ["is_malicious", "subtype"]]
    X = df[feature_cols].values
    y = df["is_malicious"].values
    subtypes = df["subtype"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = ["RF_only", "IF_only", "RF_IF_average", "Stacked_Full"]
    records = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        sub_test = subtypes[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 1. Random Forest
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train_scaled, y_train)
        rf_prob_train = rf.predict_proba(X_train_scaled)[:, 1]
        rf_prob_test = rf.predict_proba(X_test_scaled)[:, 1]

        # 2. Isolation Forest (unsupervised on scaled features)
        iso = IsolationForest(contamination=0.25, random_state=42, n_jobs=-1)
        iso.fit(X_train_scaled)
        iso_score_train = -iso.decision_function(X_train_scaled)
        iso_score_test = -iso.decision_function(X_test_scaled)
        iso_norm_train = (iso_score_train - iso_score_train.min()) / (iso_score_train.max() - iso_score_train.min() + 1e-12)
        iso_norm_test = (iso_score_test - iso_score_train.min()) / (iso_score_train.max() - iso_score_train.min() + 1e-12)
        iso_norm_test = np.clip(iso_norm_test, 0.0, 1.0)

        # 3. Simple Average
        avg_prob_test = 0.5 * rf_prob_test + 0.5 * iso_norm_test

        # 4. Stacked Ensemble (Gradient Boosting Meta-Learner)
        # Inner CV for meta-learner training
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        meta_X_train = np.zeros((len(X_train), 2))
        for in_train, in_val in inner_skf.split(X_train, y_train):
            rf_in = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf_in.fit(X_train_scaled[in_train], y_train[in_train])
            meta_X_train[in_val, 0] = rf_in.predict_proba(X_train_scaled[in_val])[:, 1]

            iso_in = IsolationForest(contamination=0.25, random_state=42, n_jobs=-1)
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

            # Subtype recall
            obvious_mask = (sub_test == "obvious")
            stealthy_mask = (sub_test == "stealthy")
            sleeper_mask = (sub_test == "sleeper")

            rec_obvious = recall_score(y_test[obvious_mask], preds[obvious_mask], zero_division=0) if sum(obvious_mask) else 0.0
            rec_stealthy = recall_score(y_test[stealthy_mask], preds[stealthy_mask], zero_division=0) if sum(stealthy_mask) else 0.0
            rec_sleeper = recall_score(y_test[sleeper_mask], preds[sleeper_mask], zero_division=0) if sum(sleeper_mask) else 0.0

            records.append({
                "fold": fold,
                "model": model_name,
                "accuracy": round(acc * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1": round(f1 * 100, 2),
                "auc": round(auc, 4),
                "recall_obvious": round(rec_obvious * 100, 2),
                "recall_stealthy": round(rec_stealthy * 100, 2),
                "recall_sleeper": round(rec_sleeper * 100, 2)
            })

    results_df = pd.DataFrame(records)
    results_df.to_csv(output_path, index=False)
    print(f"Series D detection ablation complete! Output written to {output_path}")

    # Summary table
    summary = results_df.groupby("model").agg({
        "accuracy": ["mean", "std"],
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "f1": ["mean", "std"],
        "auc": ["mean", "std"]
    }).round(2)
    print("\nDetection Layer 5-Fold Cross-Validation Summary (Mean ± SD):")
    print(summary)

if __name__ == "__main__":
    run_detection_ablation()
