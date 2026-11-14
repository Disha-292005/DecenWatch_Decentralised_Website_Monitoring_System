#!/usr/bin/env python3
"""
scripts/exp_e2_model_comparison.py
==================================
Experiment E2 (R3.3): Comprehensive Model Comparison Suite for DecenWatch.
Benchmarks 11 machine learning models across 5 random seeds (42 to 46) with
5-fold Stratified Cross-Validation (25 folds per dataset) on both:
  1. Standard Dataset (8,000 samples, 25% malicious) from revision_package/src/run_detection_ablation.py
  2. Hard Adversarial Dataset (4,500 samples, 33.3% malicious) from ML_MINOR/generate_hard_dataset.py

Models compared:
  1.  Logistic Regression
  2.  Decision Tree (max_depth=10)
  3.  Random Forest (n_estimators=100)
  4.  HistGradientBoosting
  5.  SVM (RBF kernel, calibrated probabilities)
  6.  kNN (k=5)
  7.  MLP (hidden_layer_sizes=(64, 32))
  8.  Isolation Forest (unsupervised)
  9.  One-Class SVM (unsupervised, RBF kernel)
  10. Local Outlier Factor (unsupervised, novelty=True)
  11. Stacked Ensemble (RF + IF + GradientBoosting meta-learner, models/*.joblib logic)

Outputs:
  - results/e2_model_comparison.csv: Full fold-level records (11 models * 25 folds * 2 datasets = 550 rows)
  - Paired t-test on Hard Dataset comparing each model against Stacked Ensemble
  - Disconfirmation criterion evaluation (§13)
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats

# Suppress minor convergence/deprecation warnings
warnings.filterwarnings("ignore")

# Ensure repository root is on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.extend([ROOT, os.path.join(ROOT, "revision_package", "src"), os.path.join(ROOT, "ML_MINOR")])

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.svm import SVC, OneClassSVM
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.neural_network import MLPClassifier

# Generators
from generate_hard_dataset import generate_hard_dataset, FEATURE_COLS as HARD_FEATURE_COLS
from run_detection_ablation import generate_dataset as generate_standard_dataset

SEEDS = [42, 43, 44, 45, 46]
N_SPLITS = 5
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUTPUT_CSV = os.path.join(RESULTS_DIR, "e2_model_comparison.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "e2_summary.csv")
PAIRED_CSV = os.path.join(RESULTS_DIR, "e2_hard_paired_tests.csv")


def get_models(seed: int, contamination: float):
    """Instantiate fresh model instances with deterministic seed."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=seed),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=seed),
        "kNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed),
        "Isolation Forest": IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1),
        "One-Class SVM": OneClassSVM(kernel="rbf", nu=contamination),
        "LOF": LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=contamination, n_jobs=-1),
    }


def evaluate_stacked_ensemble(X_train_s, y_train, X_test_s, contamination: float, seed: int):
    """
    Evaluates the stacked ensemble (RF + IF + GradientBoosting meta-learner)
    matching models/*.joblib and run_hard_detection_cv.py logic using inner 3-fold CV.
    """
    t0_fit = time.time()
    # 1. Outer base models
    rf_base = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    rf_base.fit(X_train_s, y_train)

    iso_base = IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1)
    iso_base.fit(X_train_s)
    raw_s_tr = -iso_base.decision_function(X_train_s)
    min_s, max_s = raw_s_tr.min(), raw_s_tr.max()

    # 2. Inner out-of-fold training for meta-learner
    inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    meta_X_train = np.zeros((len(X_train_s), 2))

    for in_tr, in_val in inner_skf.split(X_train_s, y_train):
        rf_in = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        rf_in.fit(X_train_s[in_tr], y_train[in_tr])
        meta_X_train[in_val, 0] = rf_in.predict_proba(X_train_s[in_val])[:, 1]

        iso_in = IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1)
        iso_in.fit(X_train_s[in_tr])
        s_in = -iso_in.decision_function(X_train_s[in_val])
        meta_X_train[in_val, 1] = np.clip((s_in - s_in.min()) / (s_in.max() - s_in.min() + 1e-12), 0.0, 1.0)

    # 3. Train meta-learner
    gb_meta = GradientBoostingClassifier(n_estimators=50, random_state=seed)
    gb_meta.fit(meta_X_train, y_train)
    fit_time_ms = (time.time() - t0_fit) * 1000.0

    # 4. Predict on test set
    t0_inf = time.time()
    rf_prob_test = rf_base.predict_proba(X_test_s)[:, 1]
    raw_s_te = -iso_base.decision_function(X_test_s)
    iso_norm_test = np.clip((raw_s_te - min_s) / (max_s - min_s + 1e-12), 0.0, 1.0)

    meta_X_test = np.column_stack([rf_prob_test, iso_norm_test])
    probs = gb_meta.predict_proba(meta_X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    infer_time_ms = (time.time() - t0_inf) * 1000.0

    return probs, preds, fit_time_ms, infer_time_ms


def run_benchmark():
    print("=" * 80)
    print("EXPERIMENT E2: Comprehensive Model Benchmark Suite")
    print(f"Seeds: {SEEDS} | Splits: {N_SPLITS}-fold Stratified CV (25 evaluations per model)")
    print("=" * 80)

    # Prepare datasets
    print("\n1. Generating datasets...")
    # Standard dataset (8,000 samples: 6,000 honest, 2,000 malicious -> 25% contamination)
    df_std = generate_standard_dataset(n_honest=6000, n_malicious=2000, seed=42)
    std_features = [c for c in df_std.columns if c not in ["is_malicious", "subtype"]]
    X_std = df_std[std_features].values
    y_std = df_std["is_malicious"].values
    print(f"   Standard dataset: {X_std.shape[0]} rows, {X_std.shape[1]} features, Malicious: {y_std.mean()*100:.1f}%")

    # Hard dataset (4,500 samples: 3,000 honest, 1,500 malicious -> 33.3% contamination)
    # Using seed=99 to reproduce exact distribution of detection_hard_cv.csv
    df_hard = generate_hard_dataset(n_honest=3000, n_malicious=1500, seed=99)
    X_hard = df_hard[HARD_FEATURE_COLS].values
    y_hard = df_hard["is_malicious"].values
    print(f"   Hard dataset:     {X_hard.shape[0]} rows, {X_hard.shape[1]} features, Malicious: {y_hard.mean()*100:.1f}%")

    all_records = []
    datasets = [
        ("standard", X_std, y_std, 0.25),
        ("hard", X_hard, y_hard, 0.333),
    ]

    total_runs = len(datasets) * len(SEEDS) * N_SPLITS
    run_count = 0
    start_time_all = time.time()

    for ds_name, X, y, contam in datasets:
        print(f"\nEvaluating on '{ds_name.upper()}' dataset...")
        for seed_idx, seed in enumerate(SEEDS, 1):
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

            for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
                run_count += 1
                t_fold_start = time.time()

                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                # Standard scaling fit on train only
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_train)
                X_te_s = scaler.transform(X_test)

                # 1-10: Base & Standard models
                models = get_models(seed=seed, contamination=contam)

                for model_name, model in models.items():
                    t0_fit = time.time()
                    if model_name == "Isolation Forest":
                        model.fit(X_tr_s)
                        fit_time_ms = (time.time() - t0_fit) * 1000.0

                        t0_inf = time.time()
                        s_tr = -model.decision_function(X_tr_s)
                        s_te = -model.decision_function(X_te_s)
                        norm_te = np.clip((s_te - s_tr.min()) / (s_tr.max() - s_tr.min() + 1e-12), 0.0, 1.0)
                        probs = norm_te
                        preds = (probs >= 0.5).astype(int)
                        infer_time_ms = (time.time() - t0_inf) * 1000.0

                    elif model_name in ("One-Class SVM", "LOF"):
                        model.fit(X_tr_s)
                        fit_time_ms = (time.time() - t0_fit) * 1000.0

                        t0_inf = time.time()
                        s_te = -model.decision_function(X_te_s)
                        preds = (model.predict(X_te_s) == -1).astype(int)
                        probs = s_te
                        infer_time_ms = (time.time() - t0_inf) * 1000.0

                    else:
                        model.fit(X_tr_s, y_train)
                        fit_time_ms = (time.time() - t0_fit) * 1000.0

                        t0_inf = time.time()
                        probs = model.predict_proba(X_te_s)[:, 1]
                        preds = (probs >= 0.5).astype(int)
                        infer_time_ms = (time.time() - t0_inf) * 1000.0

                    acc = accuracy_score(y_test, preds) * 100.0
                    prec = precision_score(y_test, preds, zero_division=0) * 100.0
                    rec = recall_score(y_test, preds, zero_division=0) * 100.0
                    f1 = f1_score(y_test, preds, zero_division=0) * 100.0
                    auc = roc_auc_score(y_test, probs)

                    all_records.append({
                        "dataset": ds_name,
                        "seed": seed,
                        "fold": fold,
                        "model": model_name,
                        "accuracy": round(acc, 2),
                        "precision": round(prec, 2),
                        "recall": round(rec, 2),
                        "f1": round(f1, 2),
                        "auc": round(auc, 4),
                        "fit_time_ms": round(fit_time_ms, 2),
                        "infer_time_ms": round(infer_time_ms, 2)
                    })

                # 11: Stacked Ensemble
                ens_probs, ens_preds, ens_fit_ms, ens_inf_ms = evaluate_stacked_ensemble(
                    X_tr_s, y_train, X_te_s, contamination=contam, seed=seed
                )
                ens_acc = accuracy_score(y_test, ens_preds) * 100.0
                ens_prec = precision_score(y_test, ens_preds, zero_division=0) * 100.0
                ens_rec = recall_score(y_test, ens_preds, zero_division=0) * 100.0
                ens_f1 = f1_score(y_test, ens_preds, zero_division=0) * 100.0
                ens_auc = roc_auc_score(y_test, ens_probs)

                all_records.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "fold": fold,
                    "model": "Stacked Ensemble",
                    "accuracy": round(ens_acc, 2),
                    "precision": round(ens_prec, 2),
                    "recall": round(ens_rec, 2),
                    "f1": round(ens_f1, 2),
                    "auc": round(ens_auc, 4),
                    "fit_time_ms": round(ens_fit_ms, 2),
                    "infer_time_ms": round(ens_inf_ms, 2)
                })

                dt_fold = time.time() - t_fold_start
                print(f"[{run_count:02d}/{total_runs}] Dataset={ds_name:8s} | Seed={seed} | Fold={fold} | Stacked F1={ens_f1:5.2f}% | Time={dt_fold:.2f}s")

    elapsed_all = time.time() - start_time_all
    print(f"\nAll evaluations completed in {elapsed_all:.2f} seconds ({elapsed_all/60.0:.2f} minutes).")

    df_results = pd.DataFrame(all_records)
    df_results.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved full fold-level results to {OUTPUT_CSV} ({len(df_results)} rows).")

    # -------------------------------------------------------------
    # Summary Tables (Mean ± SD)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("E2 BENCHMARK SUMMARY (Mean ± SD over 25 folds per dataset)")
    print("=" * 80)

    summary_rows = []
    for ds_name in ["standard", "hard"]:
        sub_df = df_results[df_results["dataset"] == ds_name]
        for model_name in sorted(sub_df["model"].unique()):
            m_sub = sub_df[sub_df["model"] == model_name]
            summary_rows.append({
                "dataset": ds_name,
                "model": model_name,
                "accuracy_mean": m_sub["accuracy"].mean(),
                "accuracy_sd": m_sub["accuracy"].std(ddof=1),
                "precision_mean": m_sub["precision"].mean(),
                "precision_sd": m_sub["precision"].std(ddof=1),
                "recall_mean": m_sub["recall"].mean(),
                "recall_sd": m_sub["recall"].std(ddof=1),
                "f1_mean": m_sub["f1"].mean(),
                "f1_sd": m_sub["f1"].std(ddof=1),
                "auc_mean": m_sub["auc"].mean(),
                "auc_sd": m_sub["auc"].std(ddof=1),
                "fit_time_ms_mean": m_sub["fit_time_ms"].mean(),
                "infer_time_ms_mean": m_sub["infer_time_ms"].mean(),
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved summary metrics to {SUMMARY_CSV}.")

    # Format and display summary tables
    for ds_name in ["standard", "hard"]:
        print(f"\n--- {ds_name.upper()} DATASET METRICS ---")
        sub_sum = df_summary[df_summary["dataset"] == ds_name].copy()
        sub_sum = sub_sum.sort_values(by="f1_mean", ascending=False)
        print(f"{'Model':24s} | {'Accuracy':14s} | {'Precision':14s} | {'Recall':14s} | {'F1-Score':14s} | {'ROC-AUC':14s}")
        print("-" * 105)
        for _, row in sub_sum.iterrows():
            print(f"{row['model']:24s} | "
                  f"{row['accuracy_mean']:5.2f} ± {row['accuracy_sd']:4.2f}  | "
                  f"{row['precision_mean']:5.2f} ± {row['precision_sd']:4.2f}  | "
                  f"{row['recall_mean']:5.2f} ± {row['recall_sd']:4.2f}  | "
                  f"{row['f1_mean']:5.2f} ± {row['f1_sd']:4.2f}  | "
                  f"{row['auc_mean']:.4f} ± {row['auc_sd']:.4f}")

    # -------------------------------------------------------------
    # Paired t-tests against Stacked Ensemble on Hard Dataset
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PAIRED t-TEST ON HARD DATASET (Each Model vs Stacked Ensemble across 25 folds)")
    print("Hypothesis: H0: mu_diff == 0 (where diff = Ensemble - Model)")
    print("=" * 80)

    hard_df = df_results[df_results["dataset"] == "hard"]
    pivot_f1 = hard_df.pivot(index=["seed", "fold"], columns="model", values="f1")
    pivot_auc = hard_df.pivot(index=["seed", "fold"], columns="model", values="auc")

    paired_records = []
    ensemble_f1 = pivot_f1["Stacked Ensemble"]
    ensemble_auc = pivot_auc["Stacked Ensemble"]

    t_crit = stats.t.ppf(0.975, df=len(pivot_f1) - 1)  # 24 df

    for model_name in sorted(pivot_f1.columns):
        if model_name == "Stacked Ensemble":
            continue

        diff_f1 = ensemble_f1 - pivot_f1[model_name]
        mean_diff_f1 = diff_f1.mean()
        sd_diff_f1 = diff_f1.std(ddof=1)
        se_f1 = sd_diff_f1 / np.sqrt(len(diff_f1))
        ci_lo_f1 = mean_diff_f1 - t_crit * se_f1
        ci_hi_f1 = mean_diff_f1 + t_crit * se_f1
        t_f1, p_f1 = stats.ttest_rel(ensemble_f1, pivot_f1[model_name])

        diff_auc = ensemble_auc - pivot_auc[model_name]
        mean_diff_auc = diff_auc.mean()
        sd_diff_auc = diff_auc.std(ddof=1)
        se_auc = sd_diff_auc / np.sqrt(len(diff_auc))
        ci_lo_auc = mean_diff_auc - t_crit * se_auc
        ci_hi_auc = mean_diff_auc + t_crit * se_auc
        t_auc, p_auc = stats.ttest_rel(ensemble_auc, pivot_auc[model_name])

        # Significant if p < 0.05
        # Matches ensemble if p >= 0.05
        status_f1 = "Ensemble Wins (p<0.05)" if (p_f1 < 0.05 and mean_diff_f1 > 0) else (
            "Model Wins (p<0.05)" if (p_f1 < 0.05 and mean_diff_f1 < 0) else "Equivalent / Matches (p>=0.05)"
        )

        paired_records.append({
            "model": model_name,
            "f1_diff_mean": round(mean_diff_f1, 4),
            "f1_diff_sd": round(sd_diff_f1, 4),
            "f1_ci_95": f"[{ci_lo_f1:.4f}, {ci_hi_f1:.4f}]",
            "f1_t_stat": round(t_f1, 4),
            "f1_p_val": round(p_f1, 6),
            "auc_diff_mean": round(mean_diff_auc, 6),
            "auc_diff_sd": round(sd_diff_auc, 6),
            "auc_ci_95": f"[{ci_lo_auc:.6f}, {ci_hi_auc:.6f}]",
            "auc_t_stat": round(t_auc, 4),
            "auc_p_val": round(p_auc, 6),
            "f1_significance": status_f1,
        })

    df_paired = pd.DataFrame(paired_records)
    df_paired.to_csv(PAIRED_CSV, index=False)
    print(f"Saved paired differences to {PAIRED_CSV}.\n")

    print(f"{'Model':22s} | {'Mean Diff F1':12s} | {'95% CI (F1)':18s} | {'t-stat':8s} | {'p-value (F1)':12s} | {'F1 Verdict'}")
    print("-" * 105)
    for _, row in df_paired.iterrows():
        print(f"{row['model']:22s} | {row['f1_diff_mean']:+10.4f}% | {row['f1_ci_95']:18s} | {row['f1_t_stat']:8.4f} | {row['f1_p_val']:12.6f} | {row['f1_significance']}")

    # -------------------------------------------------------------
    # Disconfirmation Criterion Evaluation (§13)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SECTION 13 DISCONFIRMATION CRITERION EVALUATION")
    print("Criterion: 'Simple tuned Logistic Regression matches ensemble performance (p > 0.05)'")
    print("=" * 80)

    matching_models = df_paired[df_paired["f1_p_val"] >= 0.05]["model"].tolist()
    beating_models = df_paired[(df_paired["f1_p_val"] < 0.05) & (df_paired["f1_diff_mean"] < 0)]["model"].tolist()

    lr_row = df_paired[df_paired["model"] == "Logistic Regression"].iloc[0]
    rf_row = df_paired[df_paired["model"] == "Random Forest"].iloc[0]

    print(f"1. Logistic Regression vs Stacked Ensemble:")
    print(f"   Diff F1 (Ensemble - LR): {lr_row['f1_diff_mean']:+.4f}%, t = {lr_row['f1_t_stat']:.4f}, p = {lr_row['f1_p_val']:.6f}")
    if lr_row['f1_p_val'] >= 0.05:
        print("   -> DISCONFIRMED: Logistic Regression matches the ensemble performance (p >= 0.05)!")
    else:
        print(f"   -> Ensemble statistically outperforms LR (p < 0.05, mean advantage = {lr_row['f1_diff_mean']:+.4f}%).")

    print(f"\n2. Random Forest vs Stacked Ensemble:")
    print(f"   Diff F1 (Ensemble - RF): {rf_row['f1_diff_mean']:+.4f}%, t = {rf_row['f1_t_stat']:.4f}, p = {rf_row['f1_p_val']:.6f}")
    if rf_row['f1_p_val'] >= 0.05:
        print(f"   -> §13 DISCONFIRMATION MET FOR SIMPLE TREE MODEL: Random Forest matches the ensemble performance (p = {rf_row['f1_p_val']:.4f} >= 0.05)!")
    else:
        print(f"   -> Ensemble statistically outperforms RF (p < 0.05).")

    print("\n3. Complete list of models that statistically match or beat Stacked Ensemble on Hard Dataset (F1 p >= 0.05 or beat):")
    if beating_models:
        print(f"   Models beating ensemble (p < 0.05, negative diff): {beating_models}")
    if matching_models:
        print(f"   Models matching ensemble (p >= 0.05): {matching_models}")
    if not beating_models and not matching_models:
        print("   None. The Stacked Ensemble significantly beats all simple models.")


if __name__ == "__main__":
    run_benchmark()

