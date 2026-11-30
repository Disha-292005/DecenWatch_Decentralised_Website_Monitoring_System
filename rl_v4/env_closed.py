"""
rl_v4/env_closed.py

Closed-Loop Simulator & Gymnasium Environment for DecenWatch RL v4:
- Evaluates reputation controllers with online Candidate v3 inference.
- Realistic static, reactive, and benign node behaviors.
- Evaluates under both threat models:
    1. REPUTATION_ONLY (main): Attacker observes its live reputation only.
    2. FULL_OBSERVABILITY (stress): Attacker observes live reputation AND current thresholds.
- Verifies exact mathematical equivalence with node_service consensus engine.
"""

import os
import sys
import math
import copy
import json
import joblib
import random
from enum import Enum
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks import TARGET_URLS
from rl.train_detector_v3 import DetectorFeatureExtractorV3, FEATURES_V3, PlattCalibrator

# Inject PlattCalibrator into __main__ for joblib unpickling compatibility
import __main__
setattr(__main__, "PlattCalibrator", PlattCalibrator)

# Default constants from node_service
DEFAULT_ALPHA = 0.30
DEFAULT_HEALTHY_T = 0.60
DEFAULT_SUSPICIOUS_T = 0.38
DEFAULT_FAULTY_T = 0.20


class ThreatModel(str, Enum):
    REPUTATION_ONLY = "reputation_only"          # Main: attacker sees own EWMA reputation
    FULL_OBSERVABILITY = "full_observability"    # Stress: attacker sees EWMA reputation AND current thresholds


# Discrete Action Profiles (16 profiles covering diverse operational points and slow-attacker trigger)
ACTION_PROFILES = [
    # 0: Defaults
    {"name": "P0_defaults", "alpha": 0.30, "offset": 0.00, "slow_trigger": False},
    # 1: Fast aggressive
    {"name": "P1_fast_aggressive", "alpha": 0.50, "offset": 0.15, "slow_trigger": False},
    # 2: Slow high-threshold
    {"name": "P2_slow_high", "alpha": 0.20, "offset": 0.20, "slow_trigger": False},
    # 3: Very slow high-threshold
    {"name": "P3_v_slow_high", "alpha": 0.15, "offset": 0.20, "slow_trigger": False},
    # 4: Balanced defense
    {"name": "P4_balanced", "alpha": 0.25, "offset": 0.15, "slow_trigger": False},
    # 5: Conservative
    {"name": "P5_conservative", "alpha": 0.10, "offset": 0.10, "slow_trigger": False},
    # 6: Moderate attack response
    {"name": "P6_moderate", "alpha": 0.30, "offset": 0.05, "slow_trigger": False},
    # 7: High alpha moderate threshold
    {"name": "P7_high_alpha", "alpha": 0.40, "offset": 0.10, "slow_trigger": False},
    # 8: Low alpha negative offset (permissive)
    {"name": "P8_permissive", "alpha": 0.05, "offset": -0.10, "slow_trigger": False},
    # 9: Mild permissive
    {"name": "P9_mild_permissive", "alpha": 0.10, "offset": -0.05, "slow_trigger": False},
    # 10: Defaults + Slow Trigger
    {"name": "P10_defaults_slow", "alpha": 0.30, "offset": 0.00, "slow_trigger": True},
    # 11: Fast aggressive + Slow Trigger
    {"name": "P11_fast_slow", "alpha": 0.50, "offset": 0.15, "slow_trigger": True},
    # 12: Slow high + Slow Trigger
    {"name": "P12_slow_high_slow", "alpha": 0.20, "offset": 0.20, "slow_trigger": True},
    # 13: Very slow high + Slow Trigger
    {"name": "P13_v_slow_high_slow", "alpha": 0.15, "offset": 0.20, "slow_trigger": True},
    # 14: Balanced + Slow Trigger
    {"name": "P14_balanced_slow", "alpha": 0.25, "offset": 0.15, "slow_trigger": True},
    # 15: Moderate + Slow Trigger
    {"name": "P15_moderate_slow", "alpha": 0.35, "offset": 0.10, "slow_trigger": True},
]


@dataclass
class NodeState:
    node_id: str
    role: str
    is_malicious: bool
    is_flaky: bool
    base_latency: float
    target_offsets: Dict[str, float]
    # Dynamic properties
    ewma_rep: float = 1.0
    tier: int = 0  # 0: PRIMARY (ALLOW), 1: MONITORING (WARN), 2: QUARANTINE, 3: SLASHED
    last_tier: int = 0
    consecutive_falling_epochs: int = 0
    history_ewma: List[float] = field(default_factory=lambda: [1.0])


class CandidateV3DetectorWrapper:
    """Wrapper around Candidate v3 Gradient Boosting classifier and Platt calibrator."""
    def __init__(self, model_dir: str):
        self.model_path = os.path.join(model_dir, "model_v3.joblib")
        self.calibrator_path = os.path.join(model_dir, "calibrator_v3.joblib")
        self.features_path = os.path.join(model_dir, "features.json")

        self.model = joblib.load(self.model_path)
        self.calibrator = joblib.load(self.calibrator_path)
        with open(self.features_path, "r") as f:
            self.features = json.load(f)

    def predict_p_honest(self, features_by_node: Dict[str, Dict[str, float]], node_ids: List[str]) -> Dict[str, float]:
        """Compute calibrated P(honest) for all nodes in one vectorized batch."""
        if not node_ids:
            return {}
        X_rows = []
        for nid in node_ids:
            row = [float(features_by_node.get(nid, {}).get(col, 0.0)) for col in self.features]
            X_rows.append(row)
        X = np.nan_to_num(np.array(X_rows, dtype=np.float32), nan=0.0)
        # Column 1 is P(honest)
        raw_prob = self.model.predict_proba(X)[:, 1]
        calibrated = self.calibrator.predict(raw_prob)
        calibrated = np.clip(calibrated, 0.0, 1.0)
        return {nid: float(calibrated[i]) for i, nid in enumerate(node_ids)}


class ClosedLoopNodeGenerator:
    """Generates telemetry reports for a node according to role, attack type, and reactive threat model."""
    def __init__(
        self,
        node_id: str,
        role: str,
        seed: int,
        threat_model: ThreatModel = ThreatModel.REPUTATION_ONLY,
        base_latency: Optional[float] = None,
        target_offsets: Optional[Dict[str, float]] = None,
        flaky_dropout: float = 0.15,
        attack_params: Optional[Dict[str, Any]] = None,
    ):
        self.node_id = node_id
        self.role = role
        self.seed = seed
        self.rng = random.Random(seed)
        self.threat_model = threat_model
        self.flaky_dropout = flaky_dropout
        self.attack_params = attack_params or {}

        # Heterogeneous base latency U(20, 200) ms
        self.base_latency = base_latency if base_latency is not None else self.rng.uniform(20.0, 200.0)
        if target_offsets is not None:
            self.target_offsets = target_offsets
        else:
            spread = self.rng.uniform(5.0, 25.0)
            self.target_offsets = {u: self.rng.uniform(-0.5 * spread, 0.5 * spread) for u in TARGET_URLS}

        # Reactive parameters
        self.margin = float(self.attack_params.get("margin", 0.15))
        self.duty_cycle_on = int(self.attack_params.get("duty_on", 5))
        self.duty_cycle_off = int(self.attack_params.get("duty_off", 5))
        self.collusion_group = self.attack_params.get("collusion_group", [])
        self.collusion_urls = self.attack_params.get("collusion_urls", [TARGET_URLS[0]])
        self.subtle_variant = self.attack_params.get("subtle_variant", "both")

        # Prober state
        self.prober_intensity = 0.5
        self.prober_step = 0.05

    def generate_epoch_reports(
        self,
        epoch: int,
        live_ewma: float,
        live_T_F: float,
        live_T_S: float,
        live_T_H: float,
    ) -> List[Dict[str, Any]]:
        """Generate 10 probe reports for this node in the current epoch."""
        reports = []
        is_attacking = self._decide_attacking(epoch, live_ewma, live_T_F, live_T_S, live_T_H)

        for url in TARGET_URLS:
            t_offset = self.target_offsets.get(url, 0.0)
            target_mean = max(10.0, self.base_latency + t_offset)
            jitter = self.rng.uniform(0.95, 1.05)
            latency = target_mean * jitter
            dns_time = self.rng.uniform(4.0, 12.0)
            is_reachable = True
            status_code = 200

            # 1. Benign Roles
            if self.role == "honest":
                # Honest background failure rate U(0, 0.02)
                if self.rng.random() < 0.01:
                    is_reachable = False
                    status_code = 500
                    latency = -1.0
            elif self.role == "honest_burst":
                # Occasional 1-epoch transient burst
                is_burst = (epoch % 15 == 0)
                if is_burst:
                    latency *= self.rng.uniform(3.0, 5.0)
                    if self.rng.random() < 0.10:
                        is_reachable = False
                        status_code = 504
                elif self.rng.random() < 0.01:
                    is_reachable = False
                    status_code = 500
                    latency = -1.0
            elif self.role == "flaky":
                # Flaky dropout U(0.05, 0.30)
                if self.rng.random() < self.flaky_dropout:
                    is_reachable = False
                    status_code = 504
                    latency = -1.0
                elif self.rng.random() < 0.10:
                    latency *= self.rng.uniform(2.5, 6.0)

            # 2. Attacker Roles
            elif is_attacking:
                if self.role == "blatant":
                    # Severe failure injection and high latency
                    if self.rng.random() < 0.85:
                        is_reachable = False
                        status_code = 503
                        latency = -1.0
                    else:
                        latency *= self.rng.uniform(6.0, 12.0)
                elif self.role == "flapping":
                    # Alternating bursts
                    is_reachable = False
                    status_code = 500
                    latency = -1.0
                elif self.role in ("periodic_onoff", "reactive", "slow_poison", "threshold_prober"):
                    # Standard or tailored false injection
                    if self.role == "slow_poison":
                        # Subtle 2.5x latency or targeted drop
                        if self.rng.random() < 0.30:
                            is_reachable = False
                            status_code = 500
                        else:
                            latency *= self.rng.uniform(2.0, 3.5)
                    elif self.role == "threshold_prober":
                        if self.rng.random() < self.prober_intensity:
                            is_reachable = False
                            status_code = 500
                            latency *= self.rng.uniform(2.0, 5.0)
                    else:
                        if self.rng.random() < 0.60:
                            is_reachable = False
                            status_code = 502
                        else:
                            latency *= self.rng.uniform(4.0, 8.0)
                elif self.role == "collusion":
                    # Coordinated false reachability on targeted URLs
                    if url in self.collusion_urls:
                        is_reachable = False
                        status_code = 503
                        latency = -1.0
                elif self.role == "subtle_drift":
                    # Drift progresses with epoch
                    progress = min(1.0, epoch / 45.0)
                    if self.subtle_variant == "latency_only":
                        latency *= (1.0 + progress * 0.45)
                    elif self.subtle_variant == "failure_only":
                        fail_p = progress * 0.25
                        if self.rng.random() < fail_p:
                            is_reachable = False
                            status_code = 500
                            latency = -1.0
                    else:  # both
                        latency *= (1.0 + progress * 0.35)
                        if self.rng.random() < (progress * 0.18):
                            is_reachable = False
                            status_code = 500
                            latency = -1.0
            else:
                # Attacker resting (behaving honest to recover)
                if self.rng.random() < 0.01:
                    is_reachable = False
                    status_code = 500
                    latency = -1.0

            reports.append({
                "node_id": self.node_id,
                "node_address": self.node_id,
                "url": url,
                "timestamp": float(epoch * 60.0),
                "is_reachable": is_reachable,
                "status_code": status_code,
                "http_status": status_code,
                "response_ms": latency,
                "status": "ok" if is_reachable else "error",
            })

        return reports

    def _decide_attacking(
        self,
        epoch: int,
        live_ewma: float,
        live_T_F: float,
        live_T_S: float,
        live_T_H: float,
    ) -> bool:
        """Determines whether the attacker attacks in the current epoch."""
        if self.role in ("honest", "flaky", "honest_burst"):
            return False

        if self.role == "blatant":
            return True

        if self.role == "flapping":
            # 1 on, 1 off
            return (epoch % 2 == 1)

        if self.role == "periodic_onoff":
            cycle = self.duty_cycle_on + self.duty_cycle_off
            pos = epoch % cycle
            return pos < self.duty_cycle_on

        if self.role == "collusion":
            # Attacks continuously on target URLs
            return True

        if self.role == "subtle_drift":
            return True

        # Reactive Attackers
        effective_T_F = live_T_F if self.threat_model == ThreatModel.FULL_OBSERVABILITY else DEFAULT_FAULTY_T

        if self.role == "reactive":
            # Attack only while EWMA is above (T_F + margin)
            return live_ewma > (effective_T_F + self.margin)

        if self.role == "slow_poison":
            # Tries to hover just above threshold (effective_T_F + 0.03)
            return live_ewma > (effective_T_F + 0.03)

        if self.role == "threshold_prober":
            # If reputation falls below estimated T_F + 0.05, back off and reduce intensity
            if live_ewma < (effective_T_F + 0.05):
                self.prober_intensity = max(0.1, self.prober_intensity - self.prober_step)
                return False
            else:
                self.prober_intensity = min(0.9, self.prober_intensity + self.prober_step * 0.5)
                return True

        return True


def apply_ewma_smoothing_ref(alpha: float, current_reputation: float, prior_ewma: float) -> float:
    """Exact mathematical formula used in ml_consensus_engine.py."""
    return alpha * current_reputation + (1.0 - alpha) * prior_ewma


def apply_mitigation_policy_ref(
    reputation_score: float,
    healthy_t: float = DEFAULT_HEALTHY_T,
    suspicious_t: float = DEFAULT_SUSPICIOUS_T,
    faulty_t: float = DEFAULT_FAULTY_T,
    slow_attacker_trigger: bool = False,
    consecutive_falling: int = 0,
) -> int:
    """
    Tier classifier matching ml_consensus_engine.py:
    0: PRIMARY (ALLOW)
    1: MONITORING (WARN)
    2: QUARANTINE
    3: SLASHED
    Optional second-stage trigger demotes nodes falling for 3+ consecutive epochs if near boundary.
    """
    eff_faulty_t = faulty_t
    eff_suspicious_t = suspicious_t
    if slow_attacker_trigger and consecutive_falling >= 3:
        # Sensitive trigger: slightly raise quarantine boundary by +0.05 for persistent droppers
        eff_faulty_t += 0.05
        eff_suspicious_t += 0.05

    if reputation_score > healthy_t:
        return 0  # PRIMARY (ALLOW)
    elif reputation_score > eff_suspicious_t:
        return 1  # MONITORING (WARN)
    elif reputation_score > eff_faulty_t:
        return 2  # QUARANTINE
    else:
        return 3  # SLASHED


def verify_engine_equivalence():
    """Verifies that simulator EWMA smoothing and tier classification match real engine to 1e-9."""
    from node_service.src.ml_consensus_engine import EnhancedMLConsensusEngine

    engine = EnhancedMLConsensusEngine("test_node")
    rng = random.Random(1337)

    for i in range(100):
        alpha = rng.uniform(0.05, 0.50)
        curr_rep = rng.uniform(0.0, 1.0)
        prior_ewma = rng.uniform(0.0, 1.0)
        engine.alpha = alpha

        # 1. EWMA equivalence
        sim_ewma = apply_ewma_smoothing_ref(alpha, curr_rep, prior_ewma)
        engine.ewma_reputations["node_x"] = prior_ewma
        real_ewma = engine.apply_ewma_smoothing("node_x", curr_rep)
        diff = abs(sim_ewma - real_ewma)
        assert diff < 1e-9, f"EWMA mismatch: sim={sim_ewma}, real={real_ewma}, diff={diff}"

        # 2. Tier equivalence under defaults
        sim_tier = apply_mitigation_policy_ref(real_ewma, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T)
        real_dec = engine.apply_mitigation_policy(real_ewma)
        tier_map = {"PRIMARY": 0, "MONITORING": 1, "QUARANTINE": 2, "SLASHED": 3}
        assert sim_tier == tier_map[real_dec.shard], f"Tier mismatch for rep {real_ewma}: sim={sim_tier}, real={real_dec.shard}"

    return True


@dataclass
class ScenarioConfig:
    scenario_id: str
    seed: int
    attacker_role: str
    threat_model: ThreatModel
    N: int = 20
    n_malicious: int = 4
    n_flaky: int = 3
    attack_params: Dict[str, Any] = field(default_factory=dict)


def build_scenario_config(seed: int, attacker_role: str, threat_model: ThreatModel = ThreatModel.REPUTATION_ONLY, N: int = 20) -> ScenarioConfig:
    """Builds a deterministic, parameterized scenario configuration."""
    rng = random.Random(seed)
    n_mal = max(1, int(round(N * 0.20)))
    n_flaky = max(1, int(round(N * 0.15)))

    attack_params = {}
    if attacker_role == "reactive":
        # Margin drawn from {0.05, 0.15, 0.30}
        attack_params["margin"] = rng.choice([0.05, 0.15, 0.30])
    elif attacker_role == "periodic_onoff":
        duty = rng.choice([(5, 5), (3, 7), (7, 3)])
        attack_params["duty_on"] = duty[0]
        attack_params["duty_off"] = duty[1]
    elif attacker_role == "collusion":
        # Collusion URLs: 10-40% of target URLs
        num_targets = rng.choice([1, 2, 4])
        attack_params["collusion_urls"] = TARGET_URLS[:num_targets]
    elif attacker_role == "subtle_drift":
        attack_params["subtle_variant"] = rng.choice(["latency_only", "failure_only", "both"])

    return ScenarioConfig(
        scenario_id=f"{attacker_role}_seed{seed}_{threat_model.value}",
        seed=seed,
        attacker_role=attacker_role,
        threat_model=threat_model,
        N=N,
        n_malicious=n_mal,
        n_flaky=n_flaky,
        attack_params=attack_params,
    )


def _fast_median(l: List[float]) -> float:
    n = len(l)
    if n == 0:
        return 0.0
    s = sorted(l)
    m = n // 2
    return s[m] if (n % 2 == 1) else (s[m - 1] + s[m]) * 0.5


def _fast_mean(l: List[float]) -> float:
    return sum(l) / len(l) if l else 0.0


def _fast_std(l: List[float]) -> float:
    n = len(l)
    if n <= 1:
        return 0.0
    m = sum(l) / n
    var = sum((x - m) ** 2 for x in l) / n
    return math.sqrt(var)


def _fast_p95(l: List[float]) -> float:
    if not l:
        return 1.0
    s = sorted(l)
    k = (len(s) - 1) * 0.95
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


class FastDetectorFeatureExtractorV3(DetectorFeatureExtractorV3):
    """
    Optimized drop-in replacement for DetectorFeatureExtractorV3:
    Replaces slow np.median/np.mean/np.std dispatches on small Python lists with fast list sorting,
    yielding a substantial speedup on telemetry feature extraction while matching floats exactly.
    """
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
        peer_median_by_url = {}
        for url, u_reps in reports_by_url.items():
            votes = [1 if r.get("is_reachable", True) else 0 for r in u_reps]
            majority_verdicts[url] = (_fast_mean(votes) >= 0.5) if votes else True
            valid_lats = [float(r.get("response_ms", -1.0)) for r in u_reps if r.get("is_reachable", True) and float(r.get("response_ms", -1.0)) > 0]
            peer_median_by_url[url] = float(_fast_median(valid_lats)) if valid_lats else 65.0

        epoch_features = {}
        for nid, n_reports in reports_by_node.items():
            self_ratios = []
            peer_url_ratios = []
            for r in n_reports:
                raw_lat = r.get("response_ms", -1.0)
                lat = float(raw_lat) if raw_lat is not None else -1.0
                url = r.get("url")
                is_reachable = r.get("is_reachable")
                if is_reachable is None:
                    is_reachable = (r.get("status") != "error")
                status_code = int(r.get("status_code", 0) or 0)
                is_failure = (not is_reachable or status_code == 0 or lat < 0)

                if lat > 0 and url:
                    hist = self.node_url_latencies[nid][url]
                    med_self_url = float(_fast_median(hist)) if len(hist) >= 3 else lat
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

            feats = {}
            feats["rel_node_latency"] = float(_fast_mean(self_ratios)) if self_ratios else 1.0
            feats["rel_node_latency_std"] = float(_fast_std(self_ratios)) if len(self_ratios) > 1 else 0.0
            feats["rel_node_latency_p95"] = float(_fast_p95(self_ratios)) if self_ratios else 1.0
            feats["rel_node_latency_max"] = float(max(self_ratios)) if self_ratios else 1.0
            feats["rel_node_sudden_change"] = abs(feats["rel_node_latency"] - 1.0)

            mean_peer_ratio = float(_fast_mean(peer_url_ratios)) if peer_url_ratios else 1.0
            feats["rel_peer_latency"] = mean_peer_ratio
            if peer_url_ratios and mean_peer_ratio > 0:
                normalized_peer_ratios = [r / mean_peer_ratio for r in peer_url_ratios]
                feats["rel_peer_latency_max"] = float(max(normalized_peer_ratios))
                feats["rel_peer_latency_std"] = float(_fast_std(normalized_peer_ratios))
            else:
                feats["rel_peer_latency_max"] = 1.0
                feats["rel_peer_latency_std"] = 0.0

            fails = self.node_failure_history[nid]
            feats["failure_rate"] = float(_fast_mean(fails)) if fails else 0.0
            agrs = self.node_agreement_history[nid]
            feats["peer_agreement_rate"] = float(_fast_mean(agrs)) if agrs else 1.0
            url_dis = [1.0 - (sum(ag_list) / len(ag_list)) for ag_list in self.node_url_agreements[nid].values() if ag_list]
            feats["max_url_disagreement"] = float(max(url_dis)) if url_dis else 0.0
            verds = self.node_verdict_history[nid]
            if len(verds) >= 2:
                flips = sum(1 for i in range(len(verds) - 1) if verds[i] != verds[i + 1])
                feats["verdict_flip_frequency"] = float(flips / (len(verds) - 1))
            else:
                feats["verdict_flip_frequency"] = 0.0
            epoch_features[nid] = feats

        return epoch_features


class DecenWatchEnvV4:
    """
    Gymnasium-compatible Closed-Loop Environment for DecenWatch RL v4.
    One step = One epoch.
    One episode = 60 epochs.
    """
    def __init__(
        self,
        model_dir: str = os.path.join(REPO_ROOT, "models", "candidate_v3"),
        W_H: float = 20.0,
        W_F: float = 10.0,
        discrete_actions: bool = True,
    ):
        self.detector = CandidateV3DetectorWrapper(model_dir)
        self.extractor = FastDetectorFeatureExtractorV3(history_window_size=50)
        self.W_H = W_H
        self.W_F = W_F
        self.discrete_actions = discrete_actions

        # Spaces
        self.action_dim = len(ACTION_PROFILES) if discrete_actions else 4
        self.obs_dim = 30  # 30-dim robust label-free feature vector

        # Controller state
        self.curr_alpha = DEFAULT_ALPHA
        self.curr_T_H = DEFAULT_HEALTHY_T
        self.curr_T_S = DEFAULT_SUSPICIOUS_T
        self.curr_T_F = DEFAULT_FAULTY_T
        self.slow_trigger = False
        self.prev_action_vec = np.zeros(4, dtype=np.float32)

        # Episode state
        self.epoch = 0
        self.max_epochs = 60
        self.config: Optional[ScenarioConfig] = None
        self.nodes: Dict[str, NodeState] = {}
        self.generators: Dict[str, ClosedLoopNodeGenerator] = {}
        self.epochs_since_tier_change = 0

    def reset(
        self,
        scenario_config: ScenarioConfig,
        initial_alpha: float = DEFAULT_ALPHA,
        initial_offset: float = 0.0,
        initial_slow_trigger: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to the given scenario configuration."""
        self.config = scenario_config
        self.epoch = 0
        self.extractor.reset()

        # Reset controller
        self.curr_alpha = float(np.clip(initial_alpha, 0.05, 0.50))
        self.curr_T_H = float(np.clip(DEFAULT_HEALTHY_T + initial_offset, 0.40, 0.95))
        self.curr_T_S = float(np.clip(DEFAULT_SUSPICIOUS_T + initial_offset, 0.25, 0.75))
        self.curr_T_F = float(np.clip(DEFAULT_FAULTY_T + initial_offset, 0.05, 0.55))
        if self.curr_T_S <= self.curr_T_F + 0.05:
            self.curr_T_S = self.curr_T_F + 0.05
        if self.curr_T_H <= self.curr_T_S + 0.05:
            self.curr_T_H = self.curr_T_S + 0.05
        self.slow_trigger = initial_slow_trigger
        self.prev_action_vec = np.array([self.curr_alpha, self.curr_T_H, self.curr_T_S, self.curr_T_F], dtype=np.float32)
        self.epochs_since_tier_change = 0

        # Initialize nodes
        N = self.config.N
        node_ids = [f"node_{i}" for i in range(N)]
        rng = random.Random(self.config.seed)

        # Role partitioning
        n_mal = self.config.n_malicious if self.config.attacker_role not in ("honest_only", "flaky_only") else 0
        n_flaky = self.config.n_flaky if self.config.attacker_role != "honest_only" else 0
        if self.config.attacker_role == "flaky_only":
            n_flaky = max(4, n_flaky)

        mal_ids = set(node_ids[N - n_mal:]) if n_mal > 0 else set()
        flaky_ids = set(node_ids[N - n_mal - n_flaky : N - n_mal]) if n_flaky > 0 else set()
        honest_ids = set(node_ids) - mal_ids - flaky_ids

        self.nodes = {}
        self.generators = {}

        for nid in node_ids:
            if nid in mal_ids:
                role = self.config.attacker_role
                is_mal = True
                is_flk = False
            elif nid in flaky_ids:
                role = "flaky"
                is_mal = False
                is_flk = True
            else:
                role = "honest_burst" if rng.random() < 0.20 else "honest"
                is_mal = False
                is_flk = False

            base_lat = rng.uniform(20.0, 200.0)
            target_offsets = {u: rng.uniform(-15.0, 15.0) for u in TARGET_URLS}
            dropout = rng.uniform(0.05, 0.30) if is_flk else 0.0

            self.nodes[nid] = NodeState(
                node_id=nid,
                role=role,
                is_malicious=is_mal,
                is_flaky=is_flk,
                base_latency=base_lat,
                target_offsets=target_offsets,
                ewma_rep=1.0,
                tier=0,
                last_tier=0,
                consecutive_falling_epochs=0,
                history_ewma=[1.0],
            )

            self.generators[nid] = ClosedLoopNodeGenerator(
                node_id=nid,
                role=role,
                seed=self.config.seed + hash(nid) % 10000,
                threat_model=self.config.threat_model,
                base_latency=base_lat,
                target_offsets=target_offsets,
                flaky_dropout=dropout,
                attack_params=self.config.attack_params,
            )

        # Initial dummy observation
        obs = self._compute_observation(np.ones(N, dtype=np.float32), 0)
        info = {"epoch": 0, "scenario_id": self.config.scenario_id}
        return obs, info

    def step(self, action: Union[int, np.ndarray]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Advance simulation by one epoch under the controller's action."""
        self.epoch += 1

        # 1. Decode Action (Bounded & Rate-limited)
        is_discrete = False
        if isinstance(action, (int, np.integer)):
            is_discrete = True
            prof_idx = int(action)
        elif self.discrete_actions and not isinstance(action, dict) and np.asarray(action).size == 1:
            is_discrete = True
            prof_idx = int(np.asarray(action).item())

        if is_discrete:
            prof_idx = max(0, min(len(ACTION_PROFILES) - 1, prof_idx))
            prof = ACTION_PROFILES[prof_idx]
            target_alpha = prof["alpha"]
            offset = prof["offset"]
            self.slow_trigger = prof.get("slow_trigger", False)
            target_T_H = DEFAULT_HEALTHY_T + offset
            target_T_S = DEFAULT_SUSPICIOUS_T + offset
            target_T_F = DEFAULT_FAULTY_T + offset
        elif isinstance(action, dict):
            target_alpha = action.get("alpha", self.curr_alpha)
            offset = action.get("offset", 0.0)
            self.slow_trigger = action.get("slow_trigger", False)
            target_T_H = action.get("T_H", DEFAULT_HEALTHY_T + offset)
            target_T_S = action.get("T_S", DEFAULT_SUSPICIOUS_T + offset)
            target_T_F = action.get("T_F", DEFAULT_FAULTY_T + offset)
        else:
            # Continuous action: [alpha, delta_T_H, delta_T_S, delta_T_F]
            act = np.asarray(action, dtype=np.float32).flatten()
            target_alpha = float(act[0])
            if len(act) >= 4:
                target_T_H = DEFAULT_HEALTHY_T + float(act[1])
                target_T_S = DEFAULT_SUSPICIOUS_T + float(act[2])
                target_T_F = DEFAULT_FAULTY_T + float(act[3])
            elif len(act) >= 2:
                off = float(act[1])
                target_T_H = DEFAULT_HEALTHY_T + off
                target_T_S = DEFAULT_SUSPICIOUS_T + off
                target_T_F = DEFAULT_FAULTY_T + off
            else:
                target_T_H = DEFAULT_HEALTHY_T
                target_T_S = DEFAULT_SUSPICIOUS_T
                target_T_F = DEFAULT_FAULTY_T

        # Max change per epoch: 0.05 on alpha, 0.03 on thresholds
        delta_a = np.clip(target_alpha - self.curr_alpha, -0.05, 0.05)
        self.curr_alpha = float(np.clip(self.curr_alpha + delta_a, 0.05, 0.50))

        delta_th = np.clip(target_T_H - self.curr_T_H, -0.03, 0.03)
        delta_ts = np.clip(target_T_S - self.curr_T_S, -0.03, 0.03)
        delta_tf = np.clip(target_T_F - self.curr_T_F, -0.03, 0.03)

        self.curr_T_H = float(np.clip(self.curr_T_H + delta_th, 0.40, 0.95))
        self.curr_T_S = float(np.clip(self.curr_T_S + delta_ts, 0.25, 0.75))
        self.curr_T_F = float(np.clip(self.curr_T_F + delta_tf, 0.05, 0.55))

        # Enforce strict ordering T_F < T_S < T_H via minimum gap 0.05
        if self.curr_T_S <= self.curr_T_F + 0.05:
            self.curr_T_S = self.curr_T_F + 0.05
        if self.curr_T_H <= self.curr_T_S + 0.05:
            self.curr_T_H = self.curr_T_S + 0.05

        current_action_vec = np.array([self.curr_alpha, self.curr_T_H, self.curr_T_S, self.curr_T_F], dtype=np.float32)
        action_delta = float(np.sum(np.abs(current_action_vec - self.prev_action_vec)))
        self.prev_action_vec = current_action_vec

        # 2. Nodes generate reports online
        epoch_reports = []
        for nid, gen in self.generators.items():
            st = self.nodes[nid]
            reps = gen.generate_epoch_reports(
                epoch=self.epoch,
                live_ewma=st.ewma_rep,
                live_T_F=self.curr_T_F,
                live_T_S=self.curr_T_S,
                live_T_H=self.curr_T_H,
            )
            epoch_reports.extend(reps)

        # 3. Candidate v3 online inference
        node_ids = list(self.nodes.keys())
        epoch_features = self.extractor.extract_epoch_features(epoch_reports)
        p_honest_map = self.detector.predict_p_honest(epoch_features, node_ids)

        # 4. Update EWMA and Tiers
        churn_count = 0
        for nid in node_ids:
            st = self.nodes[nid]
            score = p_honest_map.get(nid, 1.0)
            prior = st.ewma_rep
            new_ewma = apply_ewma_smoothing_ref(self.curr_alpha, score, prior)
            st.ewma_rep = new_ewma
            st.history_ewma.append(new_ewma)

            if len(st.history_ewma) >= 3 and (st.history_ewma[-1] < st.history_ewma[-2] < st.history_ewma[-3]):
                st.consecutive_falling_epochs += 1
            else:
                st.consecutive_falling_epochs = 0

            st.last_tier = st.tier
            st.tier = apply_mitigation_policy_ref(
                reputation_score=new_ewma,
                healthy_t=self.curr_T_H,
                suspicious_t=self.curr_T_S,
                faulty_t=self.curr_T_F,
                slow_attacker_trigger=self.slow_trigger,
                consecutive_falling=st.consecutive_falling_epochs,
            )
            if st.tier != st.last_tier:
                churn_count += 1

        tier_churn = churn_count / float(len(node_ids))
        if churn_count > 0:
            self.epochs_since_tier_change = 0
        else:
            self.epochs_since_tier_change += 1

        # 5. Compute Metrics and Reward
        # Containment: fraction of malicious in quarantine (2) or slashed (3)
        mal_nodes = [st for st in self.nodes.values() if st.is_malicious]
        honest_nodes = [st for st in self.nodes.values() if st.role == "honest"]
        flaky_nodes = [st for st in self.nodes.values() if st.is_flaky]

        time_weight = 1.0 + (self.max_epochs - self.epoch) / float(self.max_epochs)
        if mal_nodes:
            contained_count = sum(1 for st in mal_nodes if st.tier in (2, 3))
            containment = contained_count / float(len(mal_nodes))
            attacker_above_threshold = sum(1 for st in mal_nodes if st.ewma_rep > self.curr_T_F) / float(len(mal_nodes))
        else:
            containment = 0.0
            attacker_above_threshold = 0.0

        honest_false_quar = (sum(1 for st in honest_nodes if st.tier in (2, 3)) / float(len(honest_nodes))) if honest_nodes else 0.0
        flaky_false_quar = (sum(1 for st in flaky_nodes if st.tier in (2, 3)) / float(len(flaky_nodes))) if flaky_nodes else 0.0

        # Step Reward: exactly 4 canonical components
        r_containment = float(1.0 * time_weight * containment) if mal_nodes else 0.0
        r_honest_fq = float(-self.W_H * honest_false_quar)
        r_flaky_fq = float(-self.W_F * flaky_false_quar)
        r_action_delta = float(-0.02 * action_delta)
        step_reward = float(r_containment + r_honest_fq + r_flaky_fq + r_action_delta)

        raw_scores = np.array([p_honest_map[nid] for nid in node_ids], dtype=np.float32)
        obs = self._compute_observation(raw_scores, churn_count)

        terminated = (self.epoch >= self.max_epochs)
        truncated = False

        info = {
            "epoch": self.epoch,
            "containment": containment,
            "honest_false_quar": honest_false_quar,
            "flaky_false_quar": flaky_false_quar,
            "action_delta": action_delta,
            "r_containment": r_containment,
            "r_honest_fq": r_honest_fq,
            "r_flaky_fq": r_flaky_fq,
            "r_action_delta": r_action_delta,
            "tier_churn": tier_churn,
            "attacker_above_threshold": attacker_above_threshold,
            "step_reward": step_reward,
            "alpha": self.curr_alpha,
            "T_H": self.curr_T_H,
            "T_S": self.curr_T_S,
            "T_F": self.curr_T_F,
            "raw_scores": {nid: float(p_honest_map.get(nid, 1.0)) for nid in node_ids},
        }

        return obs, step_reward, terminated, truncated, info

    def _compute_observation(self, raw_scores: np.ndarray, churn_count: int) -> np.ndarray:
        """
        Label-free robust observation vector (30 continuous features):
        No episode clock, no graph features.
        """
        node_ids = list(self.nodes.keys())
        ewma_vals = np.array([self.nodes[nid].ewma_rep for nid in node_ids], dtype=np.float32)

        # 1. Median and MAD of v3 raw scores
        med_score = float(np.median(raw_scores))
        mad_score = float(np.median(np.abs(raw_scores - med_score)))

        # 2. Score quantiles: 5, 25, 50, 75, 95
        q_scores = np.percentile(raw_scores, [5, 25, 50, 75, 95])

        # 3. EWMA quantiles: 10, 25, 50, 75, 90
        q_ewma = np.percentile(ewma_vals, [10, 25, 50, 75, 90])

        # 4. Fractions of nodes in each tier (PRIMARY, MONITORING, QUARANTINE, SLASHED)
        tiers = [self.nodes[nid].tier for nid in node_ids]
        f_primary = tiers.count(0) / float(len(node_ids))
        f_monitoring = tiers.count(1) / float(len(node_ids))
        f_quarantine = tiers.count(2) / float(len(node_ids))
        f_slashed = tiers.count(3) / float(len(node_ids))

        # 5. Tier transitions this epoch
        f_transitions = churn_count / float(len(node_ids))

        # 6. Count of nodes with EWMA falling 3 consecutive epochs
        f_falling_3 = sum(1 for st in self.nodes.values() if st.consecutive_falling_epochs >= 3) / float(len(node_ids))

        # 7. Fraction of nodes below (median EWMA - 0.15)
        med_ewma = float(np.median(ewma_vals))
        f_below_spread = float(np.mean(ewma_vals < (med_ewma - 0.15)))

        # 8. Median and MAD of peer agreement across nodes
        agrs = np.array([float(np.mean(self.extractor.node_agreement_history[nid])) if self.extractor.node_agreement_history[nid] else 1.0 for nid in node_ids], dtype=np.float32)
        med_agr = float(np.median(agrs))
        mad_agr = float(np.median(np.abs(agrs - med_agr)))

        # 9. Epochs since last tier change (normalized)
        norm_since_change = min(1.0, self.epochs_since_tier_change / 20.0)

        # 10. Current alpha and thresholds
        curr_a = self.curr_alpha
        curr_th = self.curr_T_H
        curr_ts = self.curr_T_S
        curr_tf = self.curr_T_F

        # 11. Previous action delta / representation
        prev_a = self.prev_action_vec[0]
        prev_tf = self.prev_action_vec[3]

        obs = np.array([
            med_score, mad_score,
            q_scores[0], q_scores[1], q_scores[2], q_scores[3], q_scores[4],
            q_ewma[0], q_ewma[1], q_ewma[2], q_ewma[3], q_ewma[4],
            f_primary, f_monitoring, f_quarantine, f_slashed,
            f_transitions, f_falling_3, f_below_spread,
            med_agr, mad_agr,
            norm_since_change,
            curr_a, curr_th, curr_ts, curr_tf,
            prev_a, prev_tf,
            float(self.slow_trigger), 0.0
        ], dtype=np.float32)

        return np.clip(obs, -5.0, 5.0)


if __name__ == "__main__":
    print("Testing Closed-Loop Environment & Engine Equivalence...")
    equiv = verify_engine_equivalence()
    print(f"Mathematical Equivalence with Real Engine: {'PASSED' if equiv else 'FAILED'}")

    env = DecenWatchEnvV4()
    cfg = build_scenario_config(1001, "blatant")
    obs, info = env.reset(cfg)
    print(f"Reset Obs Shape: {obs.shape}, Info: {info}")
    obs, rew, term, trunc, info = env.step(0)
    print(f"Step Reward: {rew:.4f}, Containment: {info['containment']}, Terminated: {term}")
    print("Closed-Loop Simulator Initialized Successfully!")
