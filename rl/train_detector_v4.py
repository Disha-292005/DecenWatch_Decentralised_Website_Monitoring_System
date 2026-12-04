#!/usr/bin/env python3
"""
rl/train_detector_v4.py

Candidate v4 Detector Training:
- Retains all 12 scale-invariant features from Candidate v3.
- Adds 4 causal historical features:
  13. rolling_latency_slope: linear regression slope (k=10 epochs) of relative latency vs epoch.
  14. url_minority_disagreement_20: max per-URL minority disagreement over 20-epoch window.
  15. peer_verdict_correlation_top3: pairwise verdict correlation with node's top-3 most similar peers.
  16. peer_rel_latency_drift_50: long-window (50-epoch) peer-relative latency drift.
- Trained on TRAIN seeds (1000-1499) with wide latency U(20, 200) ms and flaky dropout U(0.05, 0.30).
- Platt calibrated on VAL seeds (1500-1599).
- Held-out attack variants (collusion group 4, latency-only drift) excluded from training data.
- Saves model, calibrator, and metadata to models/candidate_v4/.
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
)

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

# 16 Features (12 v3 + 4 v4 causal features)
FEATURES_V3 = [
    "rel_node_latency",
    "rel_node_latency_std",
    "rel_node_latency_p95",
    "rel_node_latency_max",
    "rel_node_sudden_change",
    "rel_peer_latency",
    "rel_peer_latency_max",
    "rel_peer_latency_std",
    "failure_rate",
    "peer_agreement_rate",
    "max_url_disagreement",
    "verdict_flip_frequency",
]

NEW_FEATURES_V4 = [
    "rolling_latency_slope",
    "url_minority_disagreement_20",
    "peer_verdict_correlation_top3",
    "peer_rel_latency_drift_50",
]

FEATURES_V4 = FEATURES_V3 + NEW_FEATURES_V4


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


class DetectorFeatureExtractorV4:
    """
    Scale-invariant causal feature extractor for Candidate v4.
    Extends v3 with rolling latency slope, 20-epoch URL disagreement,
    top-3 peer verdict correlation, and 50-epoch peer-relative drift.
    All features computed strictly causally from historical epochs.
    """
    def __init__(self, history_window_size: int = 50):
        self.history_window_size = history_window_size
        self.reset()

    def reset(self):
        # v3 state
        self.node_url_latencies = defaultdict(lambda: defaultdict(list))
        self.node_failure_history = defaultdict(list)
        self.node_agreement_history = defaultdict(list)
        self.node_url_agreements = defaultdict(lambda: defaultdict(list))
        self.node_verdict_history = defaultdict(list)

        # v4 causal state
        self.node_epoch_norm_latencies = defaultdict(list)  # epoch mean self-relative latency
        self.node_epoch_peer_rel_latencies = defaultdict(list)  # epoch mean peer-relative latency
        self.node_epoch_url_verdicts = defaultdict(lambda: defaultdict(list))  # [nid][url] -> [verdict]
        self.node_all_verdicts_flat = defaultdict(list)  # [nid] -> flat list of verdicts across (epoch, url)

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
            valid_lats = [float(r.get("response_ms", r.get("response_time_ms", -1.0)))
                          for r in u_reps if r.get("is_reachable", True) and float(r.get("response_ms", r.get("response_time_ms", -1.0))) > 0]
            peer_median_by_url[url] = float(np.median(valid_lats)) if valid_lats else 65.0

        epoch_features = {}
        all_nids = list(reports_by_node.keys())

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
                    self.node_epoch_url_verdicts[nid][url].append(1 if is_reachable else 0)
                    if len(self.node_epoch_url_verdicts[nid][url]) > self.history_window_size:
                        self.node_epoch_url_verdicts[nid][url].pop(0)

                self.node_verdict_history[nid].append(1 if is_reachable else 0)
                if len(self.node_verdict_history[nid]) > self.history_window_size:
                    self.node_verdict_history[nid].pop(0)

                self.node_all_verdicts_flat[nid].append(1 if is_reachable else 0)
                if len(self.node_all_verdicts_flat[nid]) > (self.history_window_size * len(TARGET_URLS)):
                    self.node_all_verdicts_flat[nid].pop(0)

            # --- Base v3 Features ---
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

            # --- 4 New Causal v4 Features ---
            # 13. Rolling latency slope (k=10, relative to node's own median)
            self.node_epoch_norm_latencies[nid].append(feats["rel_node_latency"])
            if len(self.node_epoch_norm_latencies[nid]) > self.history_window_size:
                self.node_epoch_norm_latencies[nid].pop(0)

            recent_norm = self.node_epoch_norm_latencies[nid][-10:]
            if len(recent_norm) >= 3:
                x_vals = np.arange(len(recent_norm))
                y_vals = np.array(recent_norm)
                x_mean = np.mean(x_vals)
                y_mean = np.mean(y_vals)
                denom = np.sum((x_vals - x_mean) ** 2)
                slope = float(np.sum((x_vals - x_mean) * (y_vals - y_mean)) / denom) if denom > 0 else 0.0
            else:
                slope = 0.0
            feats["rolling_latency_slope"] = slope

            # 14. Per-URL minority-disagreement over 20-epoch window
            url_dis_20 = []
            for url, ag_list in self.node_url_agreements[nid].items():
                if ag_list:
                    window_20 = ag_list[-20:]
                    url_dis_20.append(1.0 - float(np.mean(window_20)))
            feats["url_minority_disagreement_20"] = float(np.max(url_dis_20)) if url_dis_20 else 0.0

            # 15. Pairwise verdict correlation with top-3 most similar peers (label-free)
            # Compare flat recent verdicts with all other nodes
            my_v = np.array(self.node_all_verdicts_flat[nid][-60:])
            peer_similarities = []
            for other_nid in all_nids:
                if other_nid == nid:
                    continue
                oth_v = np.array(self.node_all_verdicts_flat[other_nid][-len(my_v):])
                if len(my_v) >= 10 and len(oth_v) == len(my_v):
                    # Agreement rate as similarity metric
                    sim = float(np.mean(my_v == oth_v))
                    peer_similarities.append(sim)

            if peer_similarities:
                peer_similarities.sort(reverse=True)
                top3_sim = peer_similarities[:3]
                feats["peer_verdict_correlation_top3"] = float(np.mean(top3_sim))
            else:
                feats["peer_verdict_correlation_top3"] = 1.0

            # 16. Long-window (50-epoch) peer-relative latency drift
            self.node_epoch_peer_rel_latencies[nid].append(feats["rel_peer_latency"])
            if len(self.node_epoch_peer_rel_latencies[nid]) > self.history_window_size:
                self.node_epoch_peer_rel_latencies[nid].pop(0)

            peer_hist = self.node_epoch_peer_rel_latencies[nid]
            if len(peer_hist) >= 15:
                baseline_med = float(np.median(peer_hist[:max(5, len(peer_hist) // 2)]))
                recent_med = float(np.median(peer_hist[-10:]))
                drift_50 = (recent_med / (baseline_med + 1e-6)) - 1.0
            else:
                drift_50 = 0.0
            feats["peer_rel_latency_drift_50"] = float(drift_50)

            epoch_features[nid] = feats

        return epoch_features


def generate_wide_latency_scenario_v4(
    spec: ScenarioSpec,
    min_lat: float = 20.0,
    max_lat: float = 200.0
) -> Tuple[Dict[int, List[Dict]], Dict[str, Dict]]:
    """Generates scenario where honest/flaky nodes have base latencies spanning U(min_lat, max_lat) ms."""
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


def _train_scenario_worker_v4(args: Tuple[str, int, Dict[str, Any], bool]) -> List[Dict[str, Any]]:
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
        reports_by_epoch, labels = generate_wide_latency_scenario_v4(spec, min_lat=20.0, max_lat=200.0)
    else:
        reports_by_epoch, labels = generate_scenario_v2(spec)

    extractor = DetectorFeatureExtractorV4(history_window_size=50)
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


def generate_v4_data_parallel(seeds: List[int], attacks: List[str], is_heldout: bool = False) -> pd.DataFrame:
    """Generates scenario data in parallel, respecting held-out variant exclusions."""
    tasks = []
    for att in attacks:
        for s in seeds:
            params = {}
            if att == "subtle_drift":
                # In training: exclude latency_only (held out)
                if not is_heldout:
                    rng = random.Random(s)
                    params = {"drift_duration": 40, "wake_epoch": 5, "subtle_variant": rng.choice(["failure_only", "latency_plus_failures"])}
                else:
                    params = {"drift_duration": 40, "wake_epoch": 5}
            elif att == "flapping":
                params = {"flap_interval": 1}
            elif att == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif att == "flaky":
                params = {"flaky_dropout": 0.20}
            elif att == "collusion":
                # In training: exclude group 4 (held out)
                if not is_heldout:
                    rng = random.Random(s)
                    params = {"lie_fraction": 0.25, "wake_epoch": 5, "collusion_group_size": rng.choice([2, 3])}
                else:
                    params = {"lie_fraction": 0.25, "wake_epoch": 5}
            elif att == "onoff_adaptive":
                params = {"onoff_mode": "adaptive", "adaptive_margin": 0.65, "wake_epoch": 5}
            elif att == "onoff_periodic":
                params = {"onoff_mode": "periodic", "off_epochs": 5, "on_epochs": 5, "wake_epoch": 5}

            # 50% standard latency, 50% wide U(20, 200) ms latency
            wide = (s % 2 == 1)
            tasks.append((att, s, params, wide))

    n_workers = min(10, mp.cpu_count() or 4)
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(_train_scenario_worker_v4, tasks)

    all_rows = [r for sub in results for r in sub]
    return pd.DataFrame(all_rows)


def train_candidate_v4():
    print("=" * 95)
    print("TRAINING CANDIDATE V4 DETECTOR (16 Scale-Invariant & Causal Historical Features)")
    print("Excluding held-out variants (collusion group 4, latency-only drift) from training data")
    print("=" * 95)

    # TRAIN seeds 1000-1499, VAL seeds 1500-1599
    train_seeds = list(range(1000, 1030))  # 30 scenarios per attack
    val_seeds = list(range(1500, 1515))    # 15 scenarios per attack

    attacks = [
        "honest_only",
        "flaky",
        "blatant",
        "subtle_drift",
        "flapping",
        "onoff_periodic",
        "collusion",
        "onoff_adaptive",
    ]

    print(f"\n[1/3] Extracting features for {len(train_seeds)} TRAIN seeds (seeds 1000-1029)...")
    t0 = time.perf_counter()
    df_fit = generate_v4_data_parallel(train_seeds, attacks, is_heldout=False)
    print(f"TRAIN dataset: {len(df_fit):,} rows in {time.perf_counter() - t0:.2f}s.")

    print(f"\n[2/3] Extracting features for {len(val_seeds)} VAL seeds (seeds 1500-1514)...")
    t0 = time.perf_counter()
    df_val = generate_v4_data_parallel(val_seeds, attacks, is_heldout=False)
    print(f"VAL dataset: {len(df_val):,} rows in {time.perf_counter() - t0:.2f}s.")

    X_fit = np.nan_to_num(df_fit[FEATURES_V4].values, nan=0.0)
    y_fit = df_fit["y_target"].values
    X_val = np.nan_to_num(df_val[FEATURES_V4].values, nan=0.0)
    y_val = df_val["y_target"].values

    print(f"\n[3/3] Fitting GradientBoostingClassifier (16 features, depth=3, lr=0.1, n_est=100)...")
    model_v4 = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    )
    t0 = time.perf_counter()
    model_v4.fit(X_fit, y_fit)
    print(f"Model fitted in {time.perf_counter() - t0:.2f}s.")

    # Validation and Platt Calibration
    raw_val_p = model_v4.predict_proba(X_val)[:, 1]
    calibrator_v4 = PlattCalibrator()
    calibrator_v4.fit(raw_val_p, y_val)
    cal_val_p = calibrator_v4.predict(raw_val_p)

    val_auc = roc_auc_score(y_val, cal_val_p)
    val_brier = brier_score_loss(y_val, cal_val_p)
    print(f"Validation ROC-AUC: {val_auc:.4f} | Brier Score: {val_brier:.4f}")

    imp_dict = dict(zip(FEATURES_V4, model_v4.feature_importances_))
    print("\nFeature Importances (v4):")
    for f_name, imp in sorted(imp_dict.items(), key=lambda x: x[1], reverse=True):
        marker = " [NEW v4]" if f_name in NEW_FEATURES_V4 else ""
        print(f"  {f_name:<32}{marker}: {imp * 100:.2f}%")

    out_dir = os.path.join(REPO_ROOT, "models", "candidate_v4")
    os.makedirs(out_dir, exist_ok=True)

    joblib.dump(model_v4, os.path.join(out_dir, "model_v4.joblib"))
    joblib.dump(calibrator_v4, os.path.join(out_dir, "calibrator_v4.joblib"))
    with open(os.path.join(out_dir, "features.json"), "w") as f:
        json.dump(FEATURES_V4, f, indent=2)

    metadata = {
        "timestamp": time.time(),
        "features": FEATURES_V4,
        "n_features": len(FEATURES_V4),
        "new_features": NEW_FEATURES_V4,
        "train_seeds": list(train_seeds),
        "val_seeds": list(val_seeds),
        "val_auc": float(val_auc),
        "val_brier": float(val_brier),
        "feature_importances": {k: float(v) for k, v in imp_dict.items()},
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved Candidate v4 model and calibrator to {out_dir}")
    return model_v4, calibrator_v4, metadata


if __name__ == "__main__":
    train_candidate_v4()
