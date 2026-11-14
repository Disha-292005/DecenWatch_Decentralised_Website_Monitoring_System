"""
rl/train_detector_v2.py

Retrains Candidate v2 Detector:
- 16 features: 14 original engine features + max_url_disagreement + verdict_flip_frequency.
- Trained on TRAIN seeds only.
- Two training configurations:
  1. Held-out: collusion and onoff_adaptive excluded from training.
  2. Included: collusion and onoff_adaptive included in training.
- Evaluates and compares three calibration methods:
  1. Standard Isotonic Regression.
  2. Platt Scaling (logistic calibration).
  3. Smoothed Isotonic Regression (monotonic continuous interpolation).
- Measures and reports plateau width and distinct output levels.
- Saves trained models and calibrators to models/candidate_v2/.
"""

import os
import sys
import time
import json
import joblib
import random
import multiprocessing as mp
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd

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
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

# 14 Original Features
FEATURES_14 = [
    'avg_latency', 'latency_var', 'std_latency', 'skewness',
    'kurtosis', 'p95_latency', 'max_latency', 'failure_rate',
    'peer_agreement_rate', 'ssl_accuracy', 'avg_rt_error',
    'report_consistency', 'sudden_change_score', 'rt_consistency'
]

# 2 Target Candidate Features:
# 1. per-URL minority-disagreement rate: max_url_disagreement
# 2. verdict flip frequency: verdict_flip_frequency
CANDIDATE_V2_ADDITIONAL = [
    'max_url_disagreement',
    'verdict_flip_frequency'
]

FEATURES_16 = FEATURES_14 + CANDIDATE_V2_ADDITIONAL


class PlattCalibrator:
    """Platt Scaling using Logistic Regression on raw model probabilities."""
    def __init__(self):
        self.lr = LogisticRegression(C=1.0, solver='lbfgs', random_state=42)
        self.fitted = False

    def fit(self, probs: np.ndarray, y: np.ndarray):
        p_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)
        self.lr.fit(logits, y)
        self.fitted = True
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        p_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)
        out = self.lr.predict_proba(logits)[:, 1]
        return np.clip(out, 0.0, 1.0)


class SmoothedIsotonicCalibrator:
    """
    Smoothed Isotonic Calibrator:
    Fits an IsotonicRegression, extracts unique knot points, and performs
    monotonic linear interpolation across knot points with regularized positive slope,
    completely eliminating zero-derivative flat plateaus.
    """
    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.knots_x = None
        self.knots_y = None

    def fit(self, probs: np.ndarray, y: np.ndarray):
        self.iso.fit(probs, y)
        
        # Grid sample to identify knots
        grid = np.linspace(0.0, 1.0, 500)
        grid_y = self.iso.predict(grid)
        
        # Deduplicate and create strictly monotonic piecewise curve
        knots_x = [0.0]
        knots_y = [float(grid_y[0])]
        
        for i in range(1, len(grid)):
            x = grid[i]
            y_val = grid_y[i]
            # If flat plateau, apply minimal monotonic gradient eps * (x - prev_x)
            if y_val <= knots_y[-1]:
                y_val = knots_y[-1] + 1e-4 * (x - knots_x[-1])
            knots_x.append(x)
            knots_y.append(min(1.0, float(y_val)))
            
        self.knots_x = np.array(knots_x)
        self.knots_y = np.array(knots_y)
        # Normalize bounds
        self.knots_y = np.clip(self.knots_y, 0.0, 1.0)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs)
        return np.clip(np.interp(probs, self.knots_x, self.knots_y), 0.0, 1.0)


class DetectorFeatureExtractorV2:
    """Causal feature extractor tracking sliding window of up to 50 reports per node."""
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
        self.node_url_agreements = defaultdict(lambda: defaultdict(list))
        self.node_last_latency = defaultdict(lambda: 65.0)

    def extract_epoch_features(self, reports: List[Dict]) -> Dict[str, Dict[str, float]]:
        reports_by_url = defaultdict(list)
        reports_by_node = defaultdict(list)
        for r in reports:
            nid = r.get("node_id") or r.get("node_address", "unknown")
            reports_by_node[nid].append(r)
            url = r.get("url")
            if url:
                reports_by_url[url].append(r)

        majority_verdicts = {}
        for url, u_reps in reports_by_url.items():
            votes = [1 if r.get("is_reachable", True) else 0 for r in u_reps]
            majority_verdicts[url] = (np.mean(votes) >= 0.5) if votes else True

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

        feats = {f: 0.0 for f in FEATURES_16}

        feats['avg_latency'] = 65.0
        feats['latency_var'] = 150.0
        feats['std_latency'] = 12.0
        feats['p95_latency'] = 85.0
        feats['max_latency'] = 90.0
        feats['failure_rate'] = 0.0
        feats['peer_agreement_rate'] = 1.0
        feats['ssl_accuracy'] = 1.0
        feats['avg_rt_error'] = 0.08
        feats['report_consistency'] = 1.0
        feats['sudden_change_score'] = 0.10
        feats['rt_consistency'] = 0.80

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

        if len(fails) > 0:
            feats['failure_rate'] = float(np.mean(fails))

        if len(ssls) > 0:
            feats['ssl_accuracy'] = float(np.mean(ssls))

        if len(agrs) > 0:
            feats['peer_agreement_rate'] = float(np.mean(agrs))

        feats['avg_rt_error'] = float(min(1.0, abs(feats['avg_latency'] - 65.0) / 1000.0))

        if len(times) > 1:
            diffs = np.diff(times)
            feats['report_consistency'] = float(np.mean(diffs < 120))

        # 15. Max per-URL minority-disagreement rate
        url_disagrees = []
        for url, ag_list in self.node_url_agreements[nid].items():
            if len(ag_list) > 0:
                url_disagrees.append(1.0 - float(np.mean(ag_list)))
        feats['max_url_disagreement'] = float(np.max(url_disagrees)) if url_disagrees else 0.0

        # 16. Verdict Flip Frequency
        if len(verdicts) >= 2:
            v_arr = np.array(verdicts)
            feats['verdict_flip_frequency'] = float(np.mean(np.diff(v_arr) != 0))

        return feats


def extract_scenario_worker(spec_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    spec = ScenarioSpec(**spec_dict)
    reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor = DetectorFeatureExtractorV2(history_window_size=50)
    rows = []

    for ep in range(1, spec.epochs + 1):
        feats_dict = extractor.extract_epoch_features(reports_by_epoch[ep])

        for nid, l in labels.items():
            is_mal = bool(l.get("is_malicious", False))
            role = l.get("role", "honest")
            onset = int(l.get("attack_onset_epoch") or 1)

            # Benign nodes (honest, flaky, and pre-onset sleeper) -> target 1
            # Active malicious attackers -> target 0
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


def build_dataset(attack_list: List[str], seeds: List[int]) -> pd.DataFrame:
    all_specs = []
    for att in attack_list:
        for s in seeds:
            params = {}
            if att == "subtle_drift":
                params = {"drift_duration": 40, "wake_epoch": 5}
            elif att == "flapping":
                params = {"flap_interval": 1}
            elif att == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif att == "flaky":
                params = {"flaky_dropout": 0.20}
            elif att == "collusion":
                params = {"lie_fraction": 0.25, "wake_epoch": 5}
            elif att == "onoff_adaptive":
                params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
            elif att == "onoff_periodic":
                params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}

            spec_att = "onoff" if "onoff" in att else att

            all_specs.append(
                ScenarioSpec(
                    N=20,
                    epochs=60,
                    attack_type=spec_att,
                    malicious_ratio=(0.0 if att in ("honest_only", "flaky") else 0.20),
                    flaky_ratio=(0.30 if att == "flaky" else 0.15),
                    attack_params=params,
                    seed=s,
                )
            )

    n_workers = min(8, mp.cpu_count() or 4)
    spec_dicts = [s.__dict__ for s in all_specs]
    with mp.Pool(processes=n_workers) as pool:
        results_nested = pool.map(extract_scenario_worker, spec_dicts)

    all_rows = [r for sub in results_nested for r in sub]
    return pd.DataFrame(all_rows)


def analyze_plateaus(probs: np.ndarray, calibrator, n_points: int = 1000) -> Tuple[int, float]:
    """
    Measures calibrator plateau behavior:
    1. Count of distinct output levels on the given sample set.
    2. Maximum plateau width: max delta x over uniform grid where output delta y < 1e-5.
    """
    cal_scores = calibrator.predict(probs)
    distinct_levels = len(np.unique(np.round(cal_scores, 4)))

    grid = np.linspace(0.0, 1.0, n_points)
    grid_y = calibrator.predict(grid)
    
    max_plateau_width = 0.0
    current_width = 0.0
    step = 1.0 / (n_points - 1)

    for i in range(1, len(grid)):
        if abs(grid_y[i] - grid_y[i - 1]) < 1e-5:
            current_width += step
            if current_width > max_plateau_width:
                max_plateau_width = current_width
        else:
            current_width = 0.0

    return distinct_levels, max_plateau_width


def run_training_experiment():
    print("=" * 90)
    print("CANDIDATE V2 DETECTOR RETRAINING & CALIBRATOR COMPARISON")
    print("=" * 90)

    train_seeds_list = list(TRAIN_SEEDS)[:20]  # 20 seeds
    fit_seeds = train_seeds_list[:14]          # 14 seeds for tree fitting
    val_seeds = train_seeds_list[14:20]        # 6 seeds for calibration validation

    print(f"Fit Seeds: {len(fit_seeds)} | Val Seeds: {len(val_seeds)}")

    # 1. Held-out training configuration
    attacks_heldout = ["honest_only", "flaky", "blatant", "subtle_drift", "flapping", "onoff_periodic"]
    print(f"\n[1/4] Generating TRAIN set (Configuration A: collusion & onoff_adaptive HELD OUT)...")
    df_a = build_dataset(attacks_heldout, train_seeds_list)
    print(f"Generated {len(df_a):,} samples across {len(attacks_heldout)} attack types.")

    df_a_fit = df_a[df_a["seed"].isin(fit_seeds)]
    df_a_val = df_a[df_a["seed"].isin(val_seeds)]

    X_fit_a = np.nan_to_num(df_a_fit[FEATURES_16].values, nan=0.0)
    y_fit_a = df_a_fit["y_target"].values
    X_val_a = np.nan_to_num(df_a_val[FEATURES_16].values, nan=0.0)
    y_val_a = df_a_val["y_target"].values

    print("Fitting GradientBoostingClassifier (16 features, Held-out Config)...")
    m_a = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    m_a.fit(X_fit_a, y_fit_a)
    raw_val_a = m_a.predict_proba(X_val_a)[:, 1]

    # Calibrators for Config A
    iso_a = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_val_a, y_val_a)
    platt_a = PlattCalibrator().fit(raw_val_a, y_val_a)
    smooth_a = SmoothedIsotonicCalibrator().fit(raw_val_a, y_val_a)

    # 2. Included training configuration
    attacks_included = ["honest_only", "flaky", "blatant", "subtle_drift", "flapping", "onoff_periodic", "collusion", "onoff_adaptive"]
    print(f"\n[2/4] Generating TRAIN set (Configuration B: collusion & onoff_adaptive INCLUDED)...")
    df_b = build_dataset(attacks_included, train_seeds_list)
    print(f"Generated {len(df_b):,} samples across {len(attacks_included)} attack types.")

    df_b_fit = df_b[df_b["seed"].isin(fit_seeds)]
    df_b_val = df_b[df_b["seed"].isin(val_seeds)]

    X_fit_b = np.nan_to_num(df_b_fit[FEATURES_16].values, nan=0.0)
    y_fit_b = df_b_fit["y_target"].values
    X_val_b = np.nan_to_num(df_b_val[FEATURES_16].values, nan=0.0)
    y_val_b = df_b_val["y_target"].values

    print("Fitting GradientBoostingClassifier (16 features, Included Config)...")
    m_b = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    m_b.fit(X_fit_b, y_fit_b)
    raw_val_b = m_b.predict_proba(X_val_b)[:, 1]

    # Calibrators for Config B
    iso_b = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_val_b, y_val_b)
    platt_b = PlattCalibrator().fit(raw_val_b, y_val_b)
    smooth_b = SmoothedIsotonicCalibrator().fit(raw_val_b, y_val_b)

    # 3. Compare Plateau Width and Distinct Levels
    print("\n[3/4] Evaluating Calibrators: Plateau Width & Distinct Output Levels...")
    cal_eval = []
    for cfg_name, raw_p, y_true, (iso, platt, smooth) in [
        ("Held-out (No Collusion / Adaptive)", raw_val_a, y_val_a, (iso_a, platt_a, smooth_a)),
        ("Included (All Attacks in Train)", raw_val_b, y_val_b, (iso_b, platt_b, smooth_b))
    ]:
        for cal_name, cal in [("Standard Isotonic", iso), ("Platt Scaling", platt), ("Smoothed Isotonic", smooth)]:
            preds = cal.predict(raw_p)
            auc = roc_auc_score(y_true, preds)
            brier = brier_score_loss(y_true, preds)
            distinct_lvls, max_plateau = analyze_plateaus(raw_p, cal)
            cal_eval.append({
                "Training Set": cfg_name,
                "Calibrator": cal_name,
                "ROC-AUC": auc,
                "Brier Score": brier,
                "Distinct Output Levels": distinct_lvls,
                "Max Plateau Width (prob space)": max_plateau
            })

    df_eval = pd.DataFrame(cal_eval)
    print("\n--- Calibrator Comparison Table ---")
    print(df_eval.to_string(index=False))

    # 4. Save Artifacts to models/candidate_v2/
    out_dir = os.path.join(REPO_ROOT, "models", "candidate_v2")
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[4/4] Saving final Candidate v2 models and calibrators to: {out_dir}")

    # We save the model trained on Included configuration with both Platt and Smoothed Isotonic
    joblib.dump(m_b, os.path.join(out_dir, "model_16feat.joblib"))
    joblib.dump(platt_b, os.path.join(out_dir, "calibrator_platt.joblib"))
    joblib.dump(smooth_b, os.path.join(out_dir, "calibrator_smoothed_iso.joblib"))
    joblib.dump(iso_b, os.path.join(out_dir, "calibrator_iso.joblib"))

    # Also save Config A model for comparison
    joblib.dump(m_a, os.path.join(out_dir, "model_16feat_heldout_config.joblib"))
    joblib.dump(platt_a, os.path.join(out_dir, "calibrator_platt_heldout_config.joblib"))

    with open(os.path.join(out_dir, "features.json"), "w") as f:
        json.dump({
            "features_16": FEATURES_16,
            "features_14": FEATURES_14,
            "features_additional": CANDIDATE_V2_ADDITIONAL
        }, f, indent=2)

    metadata = {
        "timestamp": time.time(),
        "features": FEATURES_16,
        "fit_seeds": list(fit_seeds),
        "val_seeds": list(val_seeds),
        "calibrator_comparison": cal_eval
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Candidate v2 artifacts successfully written to models/candidate_v2/.")
    print("=" * 90)
    return df_eval


if __name__ == "__main__":
    run_training_experiment()

