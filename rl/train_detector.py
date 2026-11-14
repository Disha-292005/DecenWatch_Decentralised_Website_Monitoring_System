"""
rl/train_detector.py

Trains and calibrates candidate detectors for DecenWatch RL:
1. Candidate A: GradientBoosting on 14 original engine features.
2. Candidate B: GradientBoosting on 17 features (14 original + 3 new candidate features):
   - rolling_latency_slope_k10 (k=10 causal window)
   - max_url_disagreement (per-URL minority disagreement tracking)
   - verdict_flip_frequency (consecutive verdict flip frequency)
3. Calibrated with Isotonic Regression on a dedicated validation split of train seeds.
4. Strictly trained on TRAIN_ATTACKS x TRAIN_SEEDS only (collusion and onoff strictly held out).
5. Outputs saved to models/candidate/ only.
"""

import os
import sys
import time
import json
import joblib
import multiprocessing as mp
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd

# Project paths
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks_v2 import (
    ScenarioSpec,
    generate_scenario_v2,
    TARGET_URLS,
    TRAIN_ATTACKS,
    HELDOUT_ATTACKS,
    TRAIN_SEEDS,
)

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

# 14 Original Features
FEATURES_14 = [
    'avg_latency', 'latency_var', 'std_latency', 'skewness',
    'kurtosis', 'p95_latency', 'max_latency', 'failure_rate',
    'peer_agreement_rate', 'ssl_accuracy', 'avg_rt_error',
    'report_consistency', 'sudden_change_score', 'rt_consistency'
]

# 3 New Candidate Features
NEW_FEATURES = [
    'rolling_latency_slope_k10',
    'max_url_disagreement',
    'verdict_flip_frequency'
]

FEATURES_17 = FEATURES_14 + NEW_FEATURES

# Ablation Features: Candidate with failure_rate and peer_agreement_rate removed
FEATURES_ABLATION = [f for f in FEATURES_17 if f not in ('failure_rate', 'peer_agreement_rate')]


class DetectorFeatureExtractor:
    """
    Stateful causal feature extractor tracking history window <= 50 per node,
    identical to the consensus engine's causal timeline.
    Computes all 14 original features plus the 3 new candidate features.
    """

    def __init__(self, history_window_size: int = 50):
        self.history_window_size = history_window_size
        self.reset()

    def reset(self):
        self.node_latency_history = defaultdict(list)
        self.node_failure_history = defaultdict(list)
        self.node_ssl_history = defaultdict(list)
        self.node_agreement_history = defaultdict(list)
        self.node_report_times = defaultdict(list)
        self.node_verdict_history = defaultdict(list)
        # Tracks disagreements per URL for each node: url -> list of (agreed: 1, disagreed: 0)
        self.node_url_agreements = defaultdict(lambda: defaultdict(list))
        self.node_last_latency = defaultdict(lambda: 38.0)

    def extract_epoch_features(self, reports: List[Dict]) -> Dict[str, Dict[str, float]]:
        """
        Processes all reports for one epoch and extracts 17 causal features per node.
        """
        reports_by_url = defaultdict(list)
        reports_by_node = defaultdict(list)
        for r in reports:
            nid = r.get("node_id") or r.get("node_address", "unknown")
            reports_by_node[nid].append(r)
            url = r.get("url")
            if url:
                reports_by_url[url].append(r)

        # 1. Majority reachability verdicts per URL
        majority_verdicts = {}
        for url, u_reps in reports_by_url.items():
            votes = [1 if r.get("is_reachable", True) else 0 for r in u_reps]
            majority_verdicts[url] = (np.mean(votes) >= 0.5) if votes else True

        # 2. Update histories from reports
        for nid, n_reports in reports_by_node.items():
            for r in n_reports:
                raw_lat = r.get("response_ms", r.get("response_time_ms", -1.0))
                current_lat = float(raw_lat) if raw_lat is not None else -1.0
                status_code = r.get("status_code", r.get("http_status", 0))
                try:
                    status_code = int(status_code)
                except (ValueError, TypeError):
                    status_code = 0

                is_reachable = r.get("is_reachable")
                if is_reachable is None:
                    is_reachable = (r.get("status") != "error")

                is_failure = (not is_reachable or status_code == 0 or current_lat < 0)

                # History updates
                if current_lat >= 0:
                    self.node_latency_history[nid].append(current_lat)
                    self.node_last_latency[nid] = current_lat
                    if len(self.node_latency_history[nid]) > self.history_window_size:
                        self.node_latency_history[nid].pop(0)

                self.node_failure_history[nid].append(1 if is_failure else 0)
                if len(self.node_failure_history[nid]) > self.history_window_size:
                    self.node_failure_history[nid].pop(0)

                self.node_ssl_history[nid].append(1 if r.get("ssl_valid", True) else 0)
                if len(self.node_ssl_history[nid]) > self.history_window_size:
                    self.node_ssl_history[nid].pop(0)

                ts = r.get("timestamp", time.time())
                self.node_report_times[nid].append(ts)
                if len(self.node_report_times[nid]) > self.history_window_size:
                    self.node_report_times[nid].pop(0)

                url = r.get("url")
                agreed = (is_reachable == majority_verdicts[url]) if (url and url in majority_verdicts) else True
                self.node_agreement_history[nid].append(1 if agreed else 0)
                if len(self.node_agreement_history[nid]) > self.history_window_size:
                    self.node_agreement_history[nid].pop(0)

                if url:
                    self.node_url_agreements[nid][url].append(1 if agreed else 0)
                    if len(self.node_url_agreements[nid][url]) > self.history_window_size:
                        self.node_url_agreements[nid][url].pop(0)

                self.node_verdict_history[nid].append(1 if is_reachable else 0)
                if len(self.node_verdict_history[nid]) > self.history_window_size:
                    self.node_verdict_history[nid].pop(0)

        # 3. Compute feature vectors per node
        node_features = {}
        for nid in reports_by_node.keys():
            node_features[nid] = self._compute_features(nid)

        return node_features

    def _compute_features(self, nid: str) -> Dict[str, float]:
        lats = self.node_latency_history[nid]
        fails = self.node_failure_history[nid]
        ssls = self.node_ssl_history[nid]
        agrs = self.node_agreement_history[nid]
        times = self.node_report_times[nid]
        verdicts = self.node_verdict_history[nid]

        feats = {f: 0.0 for f in FEATURES_17}

        # Baseline defaults
        feats['avg_latency'] = 38.0
        feats['latency_var'] = 135.0
        feats['std_latency'] = 11.5
        feats['p95_latency'] = 58.0
        feats['max_latency'] = 72.0
        feats['failure_rate'] = 0.0
        feats['peer_agreement_rate'] = 1.0
        feats['ssl_accuracy'] = 1.0
        feats['avg_rt_error'] = 0.112
        feats['report_consistency'] = 1.0
        feats['sudden_change_score'] = 0.23
        feats['rt_consistency'] = 0.70

        if len(lats) > 0:
            arr = np.array(lats)
            avg_lat = float(np.mean(arr))
            std_lat = float(np.std(arr))
            feats['avg_latency'] = avg_lat
            feats['latency_var'] = float(np.var(arr))
            feats['std_latency'] = std_lat

            if len(lats) >= 3 and std_lat > 0:
                feats['skewness'] = float(np.mean(((arr - avg_lat) / std_lat) ** 3))
            if len(lats) >= 4 and std_lat > 0:
                feats['kurtosis'] = float(np.mean(((arr - avg_lat) / std_lat) ** 4) - 3.0)

            feats['p95_latency'] = float(np.percentile(arr, 95))
            feats['max_latency'] = float(np.max(arr))
            feats['rt_consistency'] = float(max(0.0, 1.0 - (std_lat / (avg_lat + 1e-9))))
            feats['sudden_change_score'] = float(min(1.0, abs(self.node_last_latency[nid] - avg_lat) / (avg_lat + 1e-9)))

            # Candidate Feature 1: Rolling Latency Slope (k=10)
            k = min(10, len(lats))
            if k >= 3:
                x = np.arange(k)
                y = arr[-k:]
                cov = np.cov(x, y)[0, 1]
                var_x = np.var(x, ddof=1)
                feats['rolling_latency_slope_k10'] = float(cov / var_x) if var_x > 0 else 0.0

        if len(fails) > 0:
            feats['failure_rate'] = float(np.mean(fails))

        if len(ssls) > 0:
            feats['ssl_accuracy'] = float(np.mean(ssls))

        if len(agrs) > 0:
            feats['peer_agreement_rate'] = float(np.mean(agrs))

        feats['avg_rt_error'] = float(min(1.0, abs(feats['avg_latency'] - 150.0) / 1000.0))

        if len(times) > 1:
            diffs = np.diff(times)
            feats['report_consistency'] = float(np.mean(diffs < 120))

        # Candidate Feature 2: Max per-URL minority disagreement rate
        # For each URL, compute fraction of reports where this node disagreed with majority
        url_disagrees = []
        for url, ag_list in self.node_url_agreements[nid].items():
            if len(ag_list) > 0:
                url_disagrees.append(1.0 - float(np.mean(ag_list)))
        feats['max_url_disagreement'] = float(np.max(url_disagrees)) if url_disagrees else 0.0

        # Candidate Feature 3: Verdict Flip Frequency
        if len(verdicts) >= 2:
            v_arr = np.array(verdicts)
            feats['verdict_flip_frequency'] = float(np.mean(np.diff(v_arr) != 0))

        return feats


def extract_scenario_data(spec_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Worker task extracting causal features from one scenario."""
    spec = ScenarioSpec(**spec_dict)
    reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor = DetectorFeatureExtractor(history_window_size=50)
    rows = []

    for ep in range(1, spec.epochs + 1):
        feats_dict = extractor.extract_epoch_features(reports_by_epoch[ep])

        for nid, l in labels.items():
            is_mal = bool(l.get("is_malicious", False))
            role = l.get("role", "honest")
            onset = int(l.get("attack_onset_epoch") or 1)

            # Ground truth for detector training:
            # Honest and Flaky nodes are BENIGN (target = 1, i.e. Honest).
            # Active malicious nodes are ATTACKERS (target = 0, i.e. Malicious).
            # Pre-onset malicious nodes behave honestly (target = 1).
            is_active_attack = (is_mal and ep >= onset)
            y_target = 0 if is_active_attack else 1

            row = {
                "attack_type": spec.attack_type,
                "seed": spec.seed,
                "epoch": ep,
                "node_id": nid,
                "role": role,
                "is_malicious": is_mal,
                "is_active_attack": is_active_attack,
                "y_target": y_target,
            }
            row.update(feats_dict.get(nid, {}))
            rows.append(row)

    return rows


def train_and_save_candidate_detector():
    print("=" * 90)
    print("DECENWATCH DETECTOR TRAINING & CALIBRATION (TRAIN SET ONLY)")
    print("=" * 90)

    # 1. Train scenario specifications (TRAIN_ATTACKS x TRAIN_SEEDS only)
    # Excludes collusion and onoff completely from training!
    train_seeds_list = list(TRAIN_SEEDS)[:20]  # 20 seeds per train attack
    fit_seeds = train_seeds_list[:14]          # 14 seeds for tree fitting
    val_seeds = train_seeds_list[14:20]        # 6 seeds for isotonic calibration

    print(f"TRAIN Attacks: {TRAIN_ATTACKS}")
    print(f"Held-out Attacks (strictly excluded from training): {HELDOUT_ATTACKS}")
    print(f"Fit Seeds: {len(fit_seeds)} ({fit_seeds[0]}..{fit_seeds[-1]}) | Val Seeds: {len(val_seeds)} ({val_seeds[0]}..{val_seeds[-1]})")

    all_specs = []
    for att in TRAIN_ATTACKS:
        for s in train_seeds_list:
            params = {}
            if att == "subtle_drift":
                params = {"drift_duration": 40, "wake_epoch": 5}
            elif att == "flapping":
                params = {"flap_interval": 1}
            elif att == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif att == "flaky":
                params = {"flaky_dropout": 0.20}

            all_specs.append(
                ScenarioSpec(
                    N=20,
                    epochs=60,
                    attack_type=att,
                    malicious_ratio=(0.0 if att in ("honest_only", "flaky") else 0.20),
                    flaky_ratio=(0.30 if att == "flaky" else 0.15),
                    attack_params=params,
                    seed=s,
                )
            )

    print(f"Building dataset across {len(all_specs)} training scenarios in parallel...")
    n_workers = min(8, mp.cpu_count() or 4)
    t0 = time.perf_counter()
    spec_dicts = [s.__dict__ for s in all_specs]
    with mp.Pool(processes=n_workers) as pool:
        results_nested = pool.map(extract_scenario_data, spec_dicts)

    all_rows = [r for sub in results_nested for r in sub]
    df = pd.DataFrame(all_rows)
    print(f"Extracted {len(df):,} total samples in {time.perf_counter() - t0:.2f} s.")

    # Split into Fit and Val sets by seed
    df_fit = df[df["seed"].isin(fit_seeds)]
    df_val = df[df["seed"].isin(val_seeds)]

    print(f"Fit Set: {len(df_fit):,} samples | Val Set: {len(df_val):,} samples")

    X_fit_14 = df_fit[FEATURES_14].values
    X_fit_17 = df_fit[FEATURES_17].values
    X_fit_abl = df_fit[FEATURES_ABLATION].values
    y_fit = df_fit["y_target"].values

    X_val_14 = df_val[FEATURES_14].values
    X_val_17 = df_val[FEATURES_17].values
    X_val_abl = df_val[FEATURES_ABLATION].values
    y_val = df_val["y_target"].values

    # Clean NaNs or Infs
    X_fit_14 = np.nan_to_num(X_fit_14, nan=0.0)
    X_fit_17 = np.nan_to_num(X_fit_17, nan=0.0)
    X_fit_abl = np.nan_to_num(X_fit_abl, nan=0.0)
    X_val_14 = np.nan_to_num(X_val_14, nan=0.0)
    X_val_17 = np.nan_to_num(X_val_17, nan=0.0)
    X_val_abl = np.nan_to_num(X_val_abl, nan=0.0)

    # -------------------------------------------------------------------------
    # 2. Train Models (GradientBoostingClassifier)
    # -------------------------------------------------------------------------
    print("\n[1/3] Fitting Candidate A (14 original), Candidate B (17 features), and Ablation (15 features)...")
    t_m14 = time.perf_counter()
    model_14 = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    model_14.fit(X_fit_14, y_fit)
    print(f"  Model A (14 features) fitted in {time.perf_counter() - t_m14:.2f} s")

    t_m17 = time.perf_counter()
    model_17 = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    model_17.fit(X_fit_17, y_fit)
    print(f"  Model B (17 features) fitted in {time.perf_counter() - t_m17:.2f} s")

    t_mabl = time.perf_counter()
    model_abl = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    model_abl.fit(X_fit_abl, y_fit)
    print(f"  Ablation Model (15 features: no failure_rate/peer_agreement) fitted in {time.perf_counter() - t_mabl:.2f} s")

    # -------------------------------------------------------------------------
    # 3. Calibrate with Isotonic Regression on Validation Split
    # -------------------------------------------------------------------------
    print("\n[2/3] Calibrating models with Isotonic Regression on Validation split...")
    raw_val_14 = model_14.predict_proba(X_val_14)[:, 1]  # P(honest)
    raw_val_17 = model_17.predict_proba(X_val_17)[:, 1]  # P(honest)
    raw_val_abl = model_abl.predict_proba(X_val_abl)[:, 1]  # P(honest)

    calibrator_14 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator_14.fit(raw_val_14, y_val)

    calibrator_17 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator_17.fit(raw_val_17, y_val)

    calibrator_abl = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator_abl.fit(raw_val_abl, y_val)

    cal_val_14 = np.clip(calibrator_14.predict(raw_val_14), 0.0, 1.0)
    cal_val_17 = np.clip(calibrator_17.predict(raw_val_17), 0.0, 1.0)
    cal_val_abl = np.clip(calibrator_abl.predict(raw_val_abl), 0.0, 1.0)

    # Validation Metrics
    auc_14 = roc_auc_score(y_val, cal_val_14)
    auc_17 = roc_auc_score(y_val, cal_val_17)
    auc_abl = roc_auc_score(y_val, cal_val_abl)
    brier_14 = brier_score_loss(y_val, cal_val_14)
    brier_17 = brier_score_loss(y_val, cal_val_17)
    brier_abl = brier_score_loss(y_val, cal_val_abl)

    print("\n--- Validation Performance on Held-Out Train Seeds ---")
    print(f"Candidate A (14 feats): ROC-AUC = {auc_14:.4f} | Brier Score = {brier_14:.4f}")
    print(f"Candidate B (17 feats): ROC-AUC = {auc_17:.4f} | Brier Score = {brier_17:.4f}")
    print(f"Ablation   (15 feats): ROC-AUC = {auc_abl:.4f} | Brier Score = {brier_abl:.4f}")

    # -------------------------------------------------------------------------
    # 4. Save Artifacts to models/candidate/ Only
    # -------------------------------------------------------------------------
    output_dir = os.path.join(REPO_ROOT, "models", "candidate")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[3/3] Saving trained candidate artifacts to: {output_dir}")

    joblib.dump(model_14, os.path.join(output_dir, "model_14feat.joblib"))
    joblib.dump(calibrator_14, os.path.join(output_dir, "calibrator_14feat.joblib"))
    joblib.dump(model_17, os.path.join(output_dir, "model_17feat.joblib"))
    joblib.dump(calibrator_17, os.path.join(output_dir, "calibrator_17feat.joblib"))
    joblib.dump(model_abl, os.path.join(output_dir, "model_ablation.joblib"))
    joblib.dump(calibrator_abl, os.path.join(output_dir, "calibrator_ablation.joblib"))

    with open(os.path.join(output_dir, "features.json"), "w") as f:
        json.dump({
            "features_14": FEATURES_14,
            "features_17": FEATURES_17,
            "features_ablation": FEATURES_ABLATION
        }, f, indent=2)

    metadata = {
        "timestamp": time.time(),
        "train_attacks": TRAIN_ATTACKS,
        "heldout_attacks": HELDOUT_ATTACKS,
        "fit_seeds": list(fit_seeds),
        "val_seeds": list(val_seeds),
        "val_auc_14": float(auc_14),
        "val_auc_17": float(auc_17),
        "val_auc_ablation": float(auc_abl),
        "val_brier_14": float(brier_14),
        "val_brier_17": float(brier_17),
        "val_brier_ablation": float(brier_abl),
    }
    with open(os.path.join(output_dir, "training_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


    print("Artifacts successfully created in models/candidate/.")
    print("=" * 90)


if __name__ == "__main__":
    train_and_save_candidate_detector()
