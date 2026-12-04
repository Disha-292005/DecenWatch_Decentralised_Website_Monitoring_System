#!/usr/bin/env python3
"""
rl/train_detector_v3.py

Candidate v3 Detector Training:
- Scale-invariant feature extraction:
  1. Per-node relative latency: latency divided by the node's own rolling median per URL.
  2. Peer-relative latency: latency divided by the peer consensus median per URL.
  3. Non-latency signals: failure_rate, agreement, max_url_disagreement, verdict_flip_frequency.
- Scale-invariant across heterogeneous base latencies (20-200 ms) and target spreads.
- Trained on TRAIN seeds only using Platt calibration.
- Saves model, calibrator, and metadata to models/candidate_v3/.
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
    ExtendedAttackReportGeneratorV2,
    TARGET_URLS,
    TRAIN_SEEDS,
)

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

# 12 Scale-Invariant Candidate v3 Features
FEATURES_V3 = [
    "rel_node_latency",          # Mean (latency / node rolling median per URL) in current epoch
    "rel_node_latency_std",      # Std of (latency / node rolling median per URL) in current epoch
    "rel_node_latency_p95",      # p95 of (latency / node rolling median per URL) in current epoch
    "rel_node_latency_max",      # Max of (latency / node rolling median per URL) in current epoch
    "rel_node_sudden_change",    # Step change |curr_mean - 1.0|
    "rel_peer_latency",          # Mean (latency / peer median URL latency) across URLs
    "rel_peer_latency_max",      # Max normalized ratio against node's own mean peer-ratio
    "rel_peer_latency_std",      # Std of normalized ratio across URLs
    "failure_rate",              # Fraction of failed/timeout probes in window
    "peer_agreement_rate",       # Fraction of reachability agreement with peer majority
    "max_url_disagreement",      # Max minority-disagreement rate on any single URL
    "verdict_flip_frequency",    # Frequency of verdict transitions (flapping)
]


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


class DetectorFeatureExtractorV3:
    """
    Scale-invariant causal feature extractor.
    Tracks rolling history per node and per (node, URL).
    Normalizes all latency telemetry by:
      (a) the node's own rolling median latency per URL, and
      (b) peer median latency per URL.
    """
    def __init__(self, history_window_size: int = 50):
        self.history_window_size = history_window_size
        self.reset()

    def reset(self):
        self.node_url_latencies = defaultdict(lambda: defaultdict(list))
        self.node_failure_history = defaultdict(list)
        self.node_agreement_history = defaultdict(list)
        self.node_url_agreements = defaultdict(lambda: defaultdict(list))
        self.node_verdict_history = defaultdict(list)

    def extract_epoch_features(self, reports: List[Dict]) -> Dict[str, Dict[str, float]]:
        reports_by_url = defaultdict(list)
        reports_by_node = defaultdict(list)
        for r in reports:
            nid = r.get("node_id") or r.get("node_address", "unknown")
            reports_by_node[nid].append(r)
            url = r.get("url")
            if url:
                reports_by_url[url].append(r)

        # 1. Majority reachability verdict per URL
        majority_verdicts = {}
        # 2. Peer median latency per URL (among reachable reports)
        peer_median_by_url = {}
        for url, u_reps in reports_by_url.items():
            votes = [1 if r.get("is_reachable", True) else 0 for r in u_reps]
            majority_verdicts[url] = (np.mean(votes) >= 0.5) if votes else True
            valid_lats = [float(r.get("response_ms", r.get("response_time_ms", -1.0))) for r in u_reps if r.get("is_reachable", True) and float(r.get("response_ms", r.get("response_time_ms", -1.0))) > 0]
            peer_median_by_url[url] = float(np.median(valid_lats)) if valid_lats else 65.0

        epoch_features = {}

        for nid, n_reports in reports_by_node.items():
            self_ratios = []
            peer_url_ratios = []

            for r in n_reports:
                raw_lat = r.get("response_ms", r.get("response_time_ms", -1.0))
                lat = float(raw_lat) if raw_lat is not None else -1.0
                url = r.get("url")
                is_reachable = r.get("is_reachable")
                if is_reachable is None:
                    is_reachable = (r.get("status") != "error")
                status_code = int(r.get("status_code", r.get("http_status", 0)) or 0)
                is_failure = (not is_reachable or status_code == 0 or lat < 0)

                if lat > 0 and url:
                    hist = self.node_url_latencies[nid][url]
                    med_self_url = float(np.median(hist)) if len(hist) >= 3 else lat
                    self_ratios.append(lat / (med_self_url + 1e-6))
                    hist.append(lat)
                    if len(hist) > self.history_window_size:
                        hist.pop(0)

                    med_peer_url = peer_median_by_url.get(url, 65.0)
                    peer_url_ratios.append(lat / (med_peer_url + 1e-6))

                self.node_failure_history[nid].append(1 if is_failure else 0)
                if len(self.node_failure_history[nid]) > self.history_window_size:
                    self.node_failure_history[nid].pop(0)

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

            # Features
            feats = {}
            feats["rel_node_latency"] = float(np.mean(self_ratios)) if self_ratios else 1.0
            feats["rel_node_latency_std"] = float(np.std(self_ratios)) if len(self_ratios) > 1 else 0.0
            feats["rel_node_latency_p95"] = float(np.percentile(self_ratios, 95)) if self_ratios else 1.0
            feats["rel_node_latency_max"] = float(np.max(self_ratios)) if self_ratios else 1.0
            feats["rel_node_sudden_change"] = abs(feats["rel_node_latency"] - 1.0)

            mean_peer_ratio = float(np.mean(peer_url_ratios)) if peer_url_ratios else 1.0
            feats["rel_peer_latency"] = mean_peer_ratio
            if peer_url_ratios and mean_peer_ratio > 0:
                normalized_peer_ratios = [r / mean_peer_ratio for r in peer_url_ratios]
                feats["rel_peer_latency_max"] = float(np.max(normalized_peer_ratios))
                feats["rel_peer_latency_std"] = float(np.std(normalized_peer_ratios))
            else:
                feats["rel_peer_latency_max"] = 1.0
                feats["rel_peer_latency_std"] = 0.0

            fails = self.node_failure_history[nid]
            feats["failure_rate"] = float(np.mean(fails)) if fails else 0.0
            agrs = self.node_agreement_history[nid]
            feats["peer_agreement_rate"] = float(np.mean(agrs)) if agrs else 1.0

            url_dis = [1.0 - float(np.mean(ag_list)) for ag_list in self.node_url_agreements[nid].values() if ag_list]
            feats["max_url_disagreement"] = float(np.max(url_dis)) if url_dis else 0.0

            verds = self.node_verdict_history[nid]
            feats["verdict_flip_frequency"] = float(np.mean(np.diff(verds) != 0)) if len(verds) >= 2 else 0.0

            epoch_features[nid] = feats

        return epoch_features


def generate_wide_latency_scenario(spec: ScenarioSpec, min_lat: float = 20.0, max_lat: float = 200.0) -> Tuple[Dict[int, List[Dict]], Dict[str, Dict]]:
    """Generates scenario where honest and flaky nodes have base latencies spanning U(min_lat, max_lat) ms."""
    rng = random.Random(spec.seed)
    node_ids = [f"node_{i}" for i in range(spec.N)]
    labels = {}

    if spec.role_assignment is not None:
        for nid in node_ids:
            role = spec.role_assignment.get(nid, "honest")
            is_mal = role not in ("honest", "flaky")
            labels[nid] = {
                "role": role,
                "is_malicious": is_mal,
                "attack_onset_epoch": (1 if is_mal else None),
            }
    else:
        n_mal = max(1, int(round(spec.N * spec.malicious_ratio))) if spec.malicious_ratio > 0 else 0
        if spec.attack_type in ("honest_only", "flaky"):
            n_mal = 0
        n_flaky = max(0, int(round(spec.N * spec.flaky_ratio))) if spec.flaky_ratio > 0 else 0
        n_honest = max(0, spec.N - n_mal - n_flaky)

        if spec.attack_type == "collusion" and n_mal > 0:
            m_size = int(spec.attack_params.get("collusion_group_size", rng.choice([2, 3, 4])))
            n_mal = min(m_size, spec.N - n_flaky)
            n_honest = max(0, spec.N - n_mal - n_flaky)

        for i in range(n_honest):
            labels[node_ids[i]] = {"role": "honest", "is_malicious": False, "attack_onset_epoch": None}
        for i in range(n_honest, n_honest + n_flaky):
            labels[node_ids[i]] = {"role": "flaky", "is_malicious": False, "attack_onset_epoch": None}
        for i in range(n_honest + n_flaky, spec.N):
            wake = spec.attack_params.get("wake_epoch", 5)
            labels[node_ids[i]] = {"role": spec.attack_type, "is_malicious": True, "attack_onset_epoch": wake}

    collusion_targets = []
    if spec.attack_type == "collusion":
        lie_frac = float(spec.attack_params.get("lie_fraction", rng.uniform(0.10, 0.40)))
        n_targets = max(1, min(len(TARGET_URLS), int(round(len(TARGET_URLS) * lie_frac))))
        sub_rng = random.Random(spec.seed + 999)
        collusion_targets = sub_rng.sample(TARGET_URLS, n_targets)

    generators = {}
    for i, nid in enumerate(node_ids):
        lb = labels[nid]
        node_seed = spec.seed + (i * 101) + 7
        node_rng = random.Random(node_seed)

        role = lb["role"]
        is_mal = lb["is_malicious"]
        wake = lb["attack_onset_epoch"] or 1

        if role in ("honest", "flaky"):
            node_base_lat = node_rng.uniform(min_lat, max_lat)
        else:
            node_base_lat = node_rng.uniform(45.0, 95.0)

        spread = node_rng.uniform(10.0, 30.0)
        target_offsets = {
            u: node_rng.uniform(-0.5 * spread, 0.5 * spread) for u in TARGET_URLS
        }
        node_mu = node_rng.uniform(3.3, 3.9)
        node_bg_fail = node_rng.uniform(0.00, 0.03)

        flaky_val = node_rng.uniform(0.05, 0.30) if role == "flaky" else 0.0
        has_spikes = (node_rng.random() < 0.50) if role == "flaky" else False

        subtle_var = spec.attack_params.get("subtle_variant") or node_rng.choice(["latency_only", "latency_plus_failures", "failure_only"])
        onoff_mode = spec.attack_params.get("onoff_mode") or node_rng.choice(["periodic", "adaptive"])

        lb["subtle_variant"] = subtle_var if role == "subtle_drift" else None
        lb["onoff_mode"] = onoff_mode if role == "onoff" else None
        lb["collusion_targets"] = collusion_targets if role == "collusion" else None

        gen = ExtendedAttackReportGeneratorV2(
            node_id=nid,
            role=role,
            is_malicious=is_mal,
            seed=node_seed,
            node_mu=node_mu,
            node_sigma=0.3,
            node_bg_failure=node_bg_fail,
            flaky_dropout=flaky_val,
            has_latency_spikes=has_spikes,
            subtle_variant=subtle_var,
            drift_duration=spec.attack_params.get("drift_duration", 40),
            collusion_targets=collusion_targets,
            onoff_mode=onoff_mode,
            off_epochs=spec.attack_params.get("off_epochs", 5),
            on_epochs=spec.attack_params.get("on_epochs", 5),
            adaptive_margin=spec.attack_params.get("adaptive_margin", 0.65),
            flap_interval=spec.attack_params.get("flap_interval", 1),
            lie_type=spec.attack_params.get("lie_type", "mixed"),
            wake_epoch=wake,
            attack_params=spec.attack_params,
            node_base_latency=node_base_lat,
            target_offsets=target_offsets,
        )
        generators[nid] = gen

    reports_by_epoch: Dict[int, List[Dict]] = {}
    for ep in range(1, spec.epochs + 1):
        ep_reports = []
        for nid in node_ids:
            is_mal = labels[nid]["is_malicious"]
            gen = generators[nid]
            for url in TARGET_URLS:
                rep, _ = gen.generate_report(nid, is_mal, url, ep)
                ep_reports.append(rep)
        reports_by_epoch[ep] = ep_reports

    return reports_by_epoch, labels


def _train_scenario_worker(args: Tuple[str, int, Dict[str, Any], bool]) -> List[Dict[str, Any]]:
    att, s, params, wide = args
    spec_att = "onoff" if "onoff" in att else att
    spec = ScenarioSpec(
        N=20,
        epochs=60,
        attack_type=spec_att,
        malicious_ratio=(0.0 if att in ["honest_only", "flaky"] else 0.20),
        flaky_ratio=(0.30 if att == "flaky" else 0.15),
        attack_params=params,
        seed=s
    )
    if wide:
        reports_by_epoch, labels = generate_wide_latency_scenario(spec, min_lat=20.0, max_lat=200.0)
    else:
        reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor = DetectorFeatureExtractorV3(history_window_size=50)
    rows = []

    for ep in range(1, spec.epochs + 1):
        feats_dict = extractor.extract_epoch_features(reports_by_epoch[ep])

        for nid, l in labels.items():
            is_mal = bool(l.get("is_malicious", False))
            role = l.get("role", "honest")
            onset = int(l.get("attack_onset_epoch") or 1)

            is_active_attack = (is_mal and ep >= onset)
            y_target = 0 if is_active_attack else 1

            row = {
                "attack_type": att,
                "seed": s,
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


def generate_training_data_parallel(seeds: List[int], attacks: List[str]) -> pd.DataFrame:
    tasks = []
    for att in attacks:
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

            # 50% standard U(45, 95) latency, 50% wide U(20, 200) latency
            wide = (s % 2 == 1)
            tasks.append((att, s, params, wide))

    n_workers = min(8, mp.cpu_count() or 4)
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(_train_scenario_worker, tasks)

    all_rows = [r for sub in results for r in sub]
    return pd.DataFrame(all_rows)


def main():
    print("=" * 95)
    print("TRAINING CANDIDATE V3 DETECTOR (Per-Node-Relative + Peer-Relative Latency Features)")
    print("Constraints: Trained on TRAIN seeds only | Platt Calibration | Scale-Invariant (20-200ms)")
    print("=" * 95)

    train_seeds_list = list(TRAIN_SEEDS)[:20]
    fit_seeds = train_seeds_list[:14]
    val_seeds = train_seeds_list[14:20]

    print(f"Fit Seeds: {len(fit_seeds)} {fit_seeds}")
    print(f"Val Seeds: {len(val_seeds)} {val_seeds}")

    attacks = [
        "honest_only",
        "flaky",
        "blatant",
        "subtle_drift",
        "flapping",
        "onoff_periodic",
        "collusion",
        "onoff_adaptive"
    ]

    print(f"\nExtracting training features in parallel across {len(attacks)} attacks and {len(train_seeds_list)} TRAIN seeds...")
    t0 = time.perf_counter()
    df_train = generate_training_data_parallel(train_seeds_list, attacks)
    print(f"Dataset generated: {len(df_train):,} total rows in {time.perf_counter() - t0:.2f}s.")

    df_fit = df_train[df_train["seed"].isin(fit_seeds)]
    df_val = df_train[df_train["seed"].isin(val_seeds)]

    X_fit = np.nan_to_num(df_fit[FEATURES_V3].values, nan=0.0)
    y_fit = df_fit["y_target"].values
    X_val = np.nan_to_num(df_val[FEATURES_V3].values, nan=0.0)
    y_val = df_val["y_target"].values

    print(f"Fit set size: {X_fit.shape[0]:,} | Validation set size: {X_val.shape[0]:,}")
    print("Fitting GradientBoostingClassifier (12 scale-invariant features)...")
    model_v3 = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    )
    t0 = time.perf_counter()
    model_v3.fit(X_fit, y_fit)
    print(f"GradientBoostingClassifier fitted in {time.perf_counter() - t0:.2f}s.")

    # Validation raw probabilities
    raw_val_p = model_v3.predict_proba(X_val)[:, 1]

    # Platt Calibration
    print("Fitting Platt Scaling calibrator...")
    calibrator_v3 = PlattCalibrator()
    calibrator_v3.fit(raw_val_p, y_val)

    calibrated_val_p = calibrator_v3.predict(raw_val_p)
    val_auc = roc_auc_score(y_val, calibrated_val_p)
    val_brier = brier_score_loss(y_val, calibrated_val_p)
    print(f"Validation AUC: {val_auc:.4f} | Brier Score: {val_brier:.4f}")

    # Feature Importances
    imp_dict = dict(zip(FEATURES_V3, model_v3.feature_importances_))
    print("\nFeature Importances:")
    for f_name, imp in sorted(imp_dict.items(), key=lambda x: x[1], reverse=True):
        print(f"  {f_name:<25}: {imp * 100:.2f}%")

    # Save to models/candidate_v3/
    out_dir = os.path.join(REPO_ROOT, "models", "candidate_v3")
    os.makedirs(out_dir, exist_ok=True)

    joblib.dump(model_v3, os.path.join(out_dir, "model_v3.joblib"))
    joblib.dump(calibrator_v3, os.path.join(out_dir, "calibrator_v3.joblib"))
    with open(os.path.join(out_dir, "features.json"), "w") as f:
        json.dump(FEATURES_V3, f, indent=2)

    metadata = {
        "timestamp": time.time(),
        "features": FEATURES_V3,
        "fit_seeds": list(fit_seeds),
        "val_seeds": list(val_seeds),
        "val_auc": float(val_auc),
        "val_brier": float(val_brier),
        "feature_importances": {k: float(v) for k, v in imp_dict.items()}
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[OK] Candidate v3 artifacts successfully written to {out_dir}")
    print("=" * 95)


if __name__ == "__main__":
    main()
