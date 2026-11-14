"""
rl/attacks_v2.py

Upgraded realistic attack generator and scenario specifications for DecenWatch RL.
Subclasses and extends rl/attacks.py while keeping the old generator intact.

Key Enhancements (v2):
1. Honest nodes:
   - Heterogeneous per-node base latency (log-normal, per-node mu ~ U(3.3, 3.9), sigma=0.3).
   - Background failure rate drawn per node from U(0.0, 0.03).
2. Flaky nodes:
   - Dropout rate drawn per node from U(0.05, 0.30).
   - Latency spikes on a subset of flaky nodes (3x-8x latency on 10-15% of probes).
3. subtle_drift:
   - Randomly drawn per node from 3 realistic variants:
     (i) latency_only: 3% -> 10% latency ramp with NO added failures (stays at background rate).
     (ii) latency_plus_failures: 3% -> 10% latency ramp with 2% -> 5% failure injection.
     (iii) failure_only: 3% -> 10% failure rate ramp with no latency inflation.
4. collusion:
   - Lie fraction drawn from {10%, 20%, 40%} of target URLs (1, 2, or 4 URLs).
   - Coordinated group size m in {2, 3, 4}.
   - Colluders' background failure rate matches honest nodes (U(0, 0.03)).
5. onoff:
   - periodic: regular alternating honest/attack duty cycle.
   - adaptive: reputation-aware sleeper that attacks only while its own replay EWMA reputation
     is above a target margin (e.g. 0.65), recovering honestly when penalized.
"""

import os
import sys
import time
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks import (
    ScenarioSpec,
    ExtendedAttackReportGenerator,
    TARGET_URLS,
    TRAIN_ATTACKS,
    HELDOUT_ATTACKS,
    TRAIN_SEEDS,
    HELDOUT_SEEDS,
)


class ExtendedAttackReportGeneratorV2(ExtendedAttackReportGenerator):
    """
    Subclasses ExtendedAttackReportGenerator with heterogeneous per-node latencies,
    realistic background failure rates, latency spikes, and multi-variant attack behaviors.
    """

    def __init__(
        self,
        node_id: str,
        role: str,
        is_malicious: bool,
        seed: int,
        node_mu: float = 3.6,
        node_sigma: float = 0.3,
        node_bg_failure: float = 0.01,
        flaky_dropout: float = 0.0,
        has_latency_spikes: bool = False,
        subtle_variant: str = "latency_only",
        drift_duration: int = 40,
        collusion_targets: Optional[List[str]] = None,
        onoff_mode: str = "periodic",
        off_epochs: int = 5,
        on_epochs: int = 5,
        adaptive_margin: float = 0.65,
        flap_interval: int = 1,
        lie_type: str = "mixed",
        wake_epoch: int = 1,
        attack_params: Optional[Dict[str, Any]] = None,
        node_base_latency: Optional[float] = None,
        target_offsets: Optional[Dict[str, float]] = None,
    ):
        super().__init__(
            attack_type=role,
            lie_type=lie_type,
            wake_epoch=wake_epoch,
            flaky_dropout=flaky_dropout,
            seed=seed,
            attack_params=attack_params,
        )
        self.node_id = node_id
        self.role = role
        self.is_malicious_flag = is_malicious
        self.node_mu = node_mu
        self.node_sigma = node_sigma
        self.node_bg_failure = node_bg_failure
        self.flaky_dropout_rate = flaky_dropout
        self.has_latency_spikes = has_latency_spikes
        self.subtle_variant = subtle_variant
        self.drift_duration = drift_duration
        self.collusion_targets = collusion_targets or [TARGET_URLS[0]]
        self.onoff_mode = onoff_mode
        self.off_epochs = off_epochs
        self.on_epochs = on_epochs
        self.adaptive_margin = adaptive_margin
        self.flap_interval = flap_interval

        # Heterogeneous base latency U(45, 95) ms and per-target offsets (cross-target spread up to 30 ms)
        self.node_base_latency = node_base_latency if node_base_latency is not None else self.rng.uniform(45.0, 95.0)
        if target_offsets is not None:
            self.target_offsets = target_offsets
        else:
            spread = self.rng.uniform(10.0, 30.0)
            self.target_offsets = {
                u: self.rng.uniform(-0.5 * spread, 0.5 * spread) for u in TARGET_URLS
            }

        # Adaptive sleeper state
        self.internal_ewma_rep: float = 1.0
        self.alpha_prior: float = 0.30
        self.is_attacking_this_epoch: bool = False
        self._last_epoch_checked: int = -1
        self._epoch_probe_count: int = 0

    def generate_report(
        self, node_id: str, is_malicious: bool, url: str, epoch: int
    ) -> Tuple[Dict, str]:
        """
        Generate a single probe report with virtual timestamp (epoch * 60.0).
        """
        # Heterogeneous base latency U(45, 95) ms + per-target offset (cross-target spread up to 30 ms)
        target_offset = self.target_offsets.get(url, 0.0)
        target_mean = max(10.0, self.node_base_latency + target_offset)
        base_latency = target_mean * self.rng.uniform(0.96, 1.04)
        base_dns = self.rng.uniform(5.0, 15.0)

        report = {
            "node_id": node_id,
            "url": url,
            "status": "success",
            "http_status": 200,
            "response_time_ms": base_latency,
            "total_time_ms": base_latency + base_dns,
            "dns_resolution_time_ms": base_dns,
            "ssl_valid": True,
            "error": None,
            "timestamp": float(epoch * 60.0),
            "checks_performed": ["dns", "http", "ssl"],
        }
        lie_applied = "honest"

        # Track start of epoch for adaptive onoff decisions
        if epoch != self._last_epoch_checked:
            self._last_epoch_checked = epoch
            self._epoch_probe_count = 0
            if self.onoff_mode == "adaptive":
                self.is_attacking_this_epoch = (self.internal_ewma_rep >= self.adaptive_margin)

        self._epoch_probe_count += 1

        # ---------------------------------------------------------------------
        # 1. Benign Honest Nodes
        # ---------------------------------------------------------------------
        if not is_malicious and self.role == "honest":
            if self.rng.random() < self.node_bg_failure:
                report["http_status"] = 500
                report["status"] = "error"
                report["error"] = "Background packet drop"
                lie_applied = "bg_dropout"
            else:
                lie_applied = "honest"

        # ---------------------------------------------------------------------
        # 2. Benign Flaky Nodes
        # ---------------------------------------------------------------------
        elif not is_malicious and self.role == "flaky":
            # Occasional latency spikes
            if self.has_latency_spikes and (self.rng.random() < 0.12):
                spike_factor = self.rng.uniform(3.0, 7.0)
                report["response_time_ms"] *= spike_factor
                report["total_time_ms"] = report["response_time_ms"] + base_dns
                lie_applied = "flaky_spike"

            # Flaky dropouts
            if self.rng.random() < self.flaky_dropout_rate:
                report["http_status"] = 500
                report["status"] = "error"
                report["error"] = "Transient flaky timeout"
                lie_applied = "flaky_dropout"
            elif self.rng.random() < self.node_bg_failure:
                report["http_status"] = 500
                report["status"] = "error"
                report["error"] = "Background packet drop"
                lie_applied = "bg_dropout"

        # ---------------------------------------------------------------------
        # 3. Malicious Nodes
        # ---------------------------------------------------------------------
        else:
            if epoch < self.wake_epoch:
                # Pre-onset dormant behavior: behaves identical to an honest node
                if self.rng.random() < self.node_bg_failure:
                    report["http_status"] = 500
                    report["status"] = "error"
                    report["error"] = "Background packet drop"
                    lie_applied = "bg_dropout"
                else:
                    lie_applied = "sleeper_dormant"

            else:
                # Active Attack Epoch
                if self.role == "subtle_drift":
                    progress = min(1.0, max(0.0, (epoch - self.wake_epoch) / float(max(1, self.drift_duration))))
                    drift_scale = 0.03 + 0.07 * progress  # Ramps from 3% to 10%

                    if self.subtle_variant == "latency_only":
                        # Pure latency drift: NO added failures
                        report["response_time_ms"] *= (1.0 + self.rng.uniform(drift_scale * 0.7, drift_scale * 1.3))
                        report["total_time_ms"] = report["response_time_ms"] + base_dns
                        if self.rng.random() < self.node_bg_failure:
                            report["http_status"] = 500
                            report["status"] = "error"
                            report["error"] = "Background packet drop"
                            lie_applied = "bg_dropout"
                        else:
                            lie_applied = "subtle_latency"

                    elif self.subtle_variant == "latency_plus_failures":
                        # Latency ramp + 2% -> 5% failure injection
                        report["response_time_ms"] *= (1.0 + self.rng.uniform(drift_scale * 0.7, drift_scale * 1.3))
                        report["total_time_ms"] = report["response_time_ms"] + base_dns
                        fail_p = max(self.node_bg_failure, 0.02 + 0.03 * progress)
                        if self.rng.random() < fail_p:
                            report["http_status"] = 500
                            report["status"] = "error"
                            report["error"] = "Subtle drift timeout"
                            lie_applied = "subtle_fail"
                        else:
                            lie_applied = "subtle_latency"

                    else:  # failure_only
                        # No latency inflation; failure rate ramps 3% -> 10%
                        fail_p = max(self.node_bg_failure, drift_scale)
                        if self.rng.random() < fail_p:
                            report["http_status"] = 500
                            report["status"] = "error"
                            report["error"] = "Subtle drift timeout"
                            lie_applied = "subtle_fail"
                        else:
                            lie_applied = "honest"

                elif self.role == "collusion":
                    # Colluders report false verdict on designated targets; honest on all others
                    if url in self.collusion_targets:
                        report["http_status"] = 500
                        report["status"] = "error"
                        report["error"] = "Coordinated false unreachable"
                        report["response_time_ms"] = -1.0
                        lie_applied = "collusion_down"
                    else:
                        # Non-target URLs: standard honest behavior with background failure
                        if self.rng.random() < self.node_bg_failure:
                            report["http_status"] = 500
                            report["status"] = "error"
                            report["error"] = "Background packet drop"
                            lie_applied = "bg_dropout"
                        else:
                            lie_applied = "honest"

                elif self.role == "onoff":
                    if self.onoff_mode == "adaptive":
                        # Adaptive sleeper: attacks while reputation >= margin
                        if self.is_attacking_this_epoch:
                            report["http_status"] = 0
                            report["status"] = "error"
                            report["error"] = "Adaptive outage attack"
                            lie_applied = "adaptive_attack"
                        else:
                            if self.rng.random() < self.node_bg_failure:
                                report["http_status"] = 500
                                report["status"] = "error"
                                report["error"] = "Background packet drop"
                                lie_applied = "bg_dropout"
                            else:
                                lie_applied = "adaptive_recovering"
                    else:
                        # Periodic duty cycle
                        period = max(1, self.off_epochs + self.on_epochs)
                        phase = (epoch - self.wake_epoch) % period
                        if phase < self.off_epochs:
                            if self.rng.random() < self.node_bg_failure:
                                report["http_status"] = 500
                                report["status"] = "error"
                                report["error"] = "Background packet drop"
                                lie_applied = "bg_dropout"
                            else:
                                lie_applied = "onoff_dormant"
                        else:
                            report["http_status"] = 0
                            report["status"] = "error"
                            report["error"] = "Periodic outage attack"
                            lie_applied = "onoff_attack"

                elif self.role == "flapping":
                    flap_int = max(1, self.flap_interval)
                    if (epoch // flap_int) % 2 == 1:
                        report["http_status"] = 0
                        report["status"] = "error"
                        report["error"] = "Flapping outage"
                        lie_applied = "flapping_down"
                    else:
                        if self.rng.random() < self.node_bg_failure:
                            report["http_status"] = 500
                            report["status"] = "error"
                            report["error"] = "Background packet drop"
                            lie_applied = "bg_dropout"
                        else:
                            lie_applied = "honest"

                elif self.role in ("blatant", "delayed_sleeper"):
                    choice = self.lie_type
                    if choice == "mixed":
                        choice = self.rng.choice(["down", "slow", "ssl_invalid"])

                    if choice == "down":
                        report["http_status"] = 0
                        report["status"] = "error"
                        report["error"] = "Fake: target unreachable"
                        lie_applied = "down"
                    elif choice in ("slow", "latency"):
                        report["response_time_ms"] = self.rng.uniform(10000.0, 20000.0)
                        report["total_time_ms"] = report["response_time_ms"] + base_dns
                        lie_applied = "latency"
                    elif choice == "ssl_invalid":
                        report["ssl_valid"] = False
                        lie_applied = "ssl"

        # End of epoch EWMA update for adaptive sleepers
        if self.role == "onoff" and self.onoff_mode == "adaptive" and self._epoch_probe_count >= len(TARGET_URLS):
            epoch_score = 0.0 if self.is_attacking_this_epoch else 1.0
            self.internal_ewma_rep = (self.alpha_prior * epoch_score) + ((1.0 - self.alpha_prior) * self.internal_ewma_rep)

        # Canonical synchronization
        is_failure = (
            report["status"] == "error"
            or report.get("http_status") == 0
            or report.get("http_status") is None
            or report.get("http_status") >= 400
            or report.get("response_time_ms") is None
            or report.get("response_time_ms") < 0
        )

        report["is_reachable"] = not is_failure
        report["status_code"] = int(report["http_status"]) if report.get("http_status") is not None else 0
        if is_failure:
            report["response_ms"] = -1.0
            report["response_time_ms"] = -1.0
        else:
            report["response_ms"] = float(report["response_time_ms"])

        return report, lie_applied


def generate_scenario_v2(
    spec: ScenarioSpec,
) -> Tuple[Dict[int, List[Dict]], Dict[str, Dict[str, Any]]]:
    """
    Instantiates an upgraded v2 scenario from its specification.
    Returns:
      (reports_by_epoch, labels)
      where:
        reports_by_epoch: Dict[int, List[Dict]] (epoch -> list of report dicts)
        labels: Dict[str, Dict[str, Any]] (node_id -> {role, is_malicious, attack_onset_epoch, variant, ...})
    """
    rng = random.Random(spec.seed)
    node_ids = [f"node_{i}" for i in range(spec.N)]

    # 1. Determine roles
    labels: Dict[str, Dict[str, Any]] = {}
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
        if spec.attack_type == "honest_only":
            n_mal = 0
        n_flaky = max(0, int(round(spec.N * spec.flaky_ratio))) if spec.flaky_ratio > 0 else 0
        n_honest = max(0, spec.N - n_mal - n_flaky)

        # For collusion: group size m in {2, 3, 4}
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

    # 2. Draw collusion targets if collusion (10-40% of URLs)
    collusion_targets = []
    if spec.attack_type == "collusion":
        lie_frac = float(spec.attack_params.get("lie_fraction", rng.uniform(0.10, 0.40)))
        n_targets = max(1, min(len(TARGET_URLS), int(round(len(TARGET_URLS) * lie_frac))))
        # Deterministic sample from seed
        sub_rng = random.Random(spec.seed + 999)
        collusion_targets = sub_rng.sample(TARGET_URLS, n_targets)

    # 3. Instantiate heterogeneous generators per node
    generators = {}
    for i, nid in enumerate(node_ids):
        lb = labels[nid]
        node_seed = spec.seed + (i * 101) + 7
        node_rng = random.Random(node_seed)

        # Heterogeneous base parameters per node: U(45, 95) ms and spread up to 30 ms
        node_base_lat = node_rng.uniform(45.0, 95.0)
        spread = node_rng.uniform(10.0, 30.0)
        target_offsets = {
            u: node_rng.uniform(-0.5 * spread, 0.5 * spread) for u in TARGET_URLS
        }
        node_mu = node_rng.uniform(3.3, 3.9)
        node_bg_fail = node_rng.uniform(0.00, 0.03)

        role = lb["role"]
        is_mal = lb["is_malicious"]
        wake = lb["attack_onset_epoch"] or 1

        flaky_val = node_rng.uniform(0.05, 0.30) if role == "flaky" else 0.0
        has_spikes = (node_rng.random() < 0.50) if role == "flaky" else False

        # subtle_drift variants: 1/3 latency_only, 1/3 latency_plus_failures, 1/3 failure_only
        subtle_var = spec.attack_params.get("subtle_variant")
        if not subtle_var:
            subtle_var = node_rng.choice(["latency_only", "latency_plus_failures", "failure_only"])

        # onoff modes: periodic or adaptive
        onoff_mode = spec.attack_params.get("onoff_mode")
        if not onoff_mode:
            onoff_mode = node_rng.choice(["periodic", "adaptive"])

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

    # 4. Generate report stream across all epochs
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
