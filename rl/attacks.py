"""
rl/attacks.py

Attack generators and scenario specifications for DecenWatch RL environment.
Extends AttackReportGenerator from scripts/exp_e1_attack_matrix.py with
time-varying drift, on-off adaptive switching, coordinated collusion, and flapping.
"""

import os
import sys
import json
import random
import hashlib
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional, Any

# Import canonical target URLs and base generator from scripts/
SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from exp_e1_attack_matrix import AttackReportGenerator, TARGET_URLS


TRAIN_ATTACKS = [
    "honest_only",
    "flaky",
    "blatant",
    "subtle_drift",
    "flapping",
]

HELDOUT_ATTACKS = [
    "collusion",
    "onoff",
]

TRAIN_SEEDS = range(1000, 2000)
HELDOUT_SEEDS = range(2000, 2500)


class ExtendedAttackReportGenerator(AttackReportGenerator):
    """
    Subclasses and extends AttackReportGenerator to support:
    - subtle_drift: time-varying 3% -> 10% latency and error drift
    - onoff: alternating honest/attack periods
    - collusion: coordinated false reports on subset of target URLs
    - flapping: rapid epoch-to-epoch alternation between honest and down
    """

    def __init__(
        self,
        attack_type: str,
        lie_type: str = "mixed",
        wake_epoch: int = 1,
        flaky_dropout: float = 0.0,
        seed: int = 42,
        attack_params: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            attack_type=attack_type,
            lie_type=lie_type,
            wake_epoch=wake_epoch,
            flaky_dropout=flaky_dropout,
            seed=seed,
        )
        self.attack_params = attack_params or {}

    def generate_report(
        self, node_id: str, is_malicious: bool, url: str, epoch: int
    ) -> Tuple[Dict, str]:
        """
        Generate a single URL probe report with strict virtual timestamps (epoch * 60.0).
        """
        base_latency = self.rng.lognormvariate(3.6, 0.3)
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

        # Benign honest or flaky nodes
        if not is_malicious:
            if self.flaky_dropout > 0.0 and self.rng.random() < self.flaky_dropout:
                report["http_status"] = 500
                report["status"] = "error"
                report["error"] = "Transient flaky timeout"
                lie_applied = "flaky_error"
            else:
                lie_applied = "honest"

        else:
            # Malicious behaviors
            if self.attack_type == "subtle_drift":
                # Time-varying drift ramping 3% -> 10%
                wake = self.wake_epoch
                if epoch < wake:
                    lie_applied = "honest"
                else:
                    duration = max(1, self.attack_params.get("drift_duration", 20))
                    progress = min(1.0, max(0.0, (epoch - wake) / float(duration)))
                    drift_scale = 0.03 + 0.07 * progress  # Ramps from 3% to 10%
                    report["response_time_ms"] *= (1.0 + self.rng.uniform(drift_scale * 0.5, drift_scale))
                    report["total_time_ms"] = report["response_time_ms"] + base_dns
                    if self.rng.random() < drift_scale:
                        report["http_status"] = 500
                        report["status"] = "error"
                        report["error"] = "Subtle drift timeout"
                        lie_applied = "down"
                    else:
                        lie_applied = "latency"

            elif self.attack_type == "onoff":
                # Periodic / duty-cycle switching: honest for off_epochs, attacks for on_epochs
                off_epochs = self.attack_params.get("off_epochs", 5)
                on_epochs = self.attack_params.get("on_epochs", 5)
                period = max(1, off_epochs + on_epochs)
                phase = (epoch - 1) % period
                if phase < off_epochs:
                    # Honest phase
                    lie_applied = "onoff_dormant"
                else:
                    # Attack phase
                    if self.lie_type == "down":
                        report["http_status"] = 0
                        report["status"] = "error"
                        report["error"] = "Fake: target unreachable"
                        lie_applied = "down"
                    elif self.lie_type == "slow":
                        report["response_time_ms"] = self.rng.uniform(10000.0, 20000.0)
                        report["total_time_ms"] = report["response_time_ms"] + base_dns
                        lie_applied = "latency"
                    else:
                        report["http_status"] = 0
                        report["status"] = "error"
                        lie_applied = "down"

            elif self.attack_type == "collusion":
                # Group of nodes agreeing on identical false verdict on designated target URLs
                collusion_targets = self.attack_params.get("collusion_targets", [TARGET_URLS[0], TARGET_URLS[1]])
                if url in collusion_targets and epoch >= self.wake_epoch:
                    # Coordinated false reachability
                    report["http_status"] = 500
                    report["status"] = "error"
                    report["error"] = "Coordinated false unreachable"
                    report["response_time_ms"] = -1.0
                    lie_applied = "collusion_down"
                else:
                    lie_applied = "honest"

            elif self.attack_type == "flapping":
                # Intermittent alternating state per epoch
                flap_interval = max(1, self.attack_params.get("flap_interval", 1))
                if (epoch // flap_interval) % 2 == 1:
                    # Active attack epoch
                    report["http_status"] = 0
                    report["status"] = "error"
                    report["error"] = "Flapping outage"
                    lie_applied = "down"
                else:
                    lie_applied = "honest"

            elif self.attack_type in ("blatant", "delayed_sleeper"):
                if self.attack_type == "delayed_sleeper" and epoch < self.wake_epoch:
                    lie_applied = "sleeper_dormant"
                else:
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

            else:
                # Default fallback to parent logic (faulty, suspicious, subtle)
                # Call parent generate_report but preserve our virtual timestamp
                parent_rep, lie_applied = super().generate_report(node_id, is_malicious, url, epoch)
                report.update(parent_rep)
                report["timestamp"] = float(epoch * 60.0)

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


@dataclass
class ScenarioSpec:
    """
    Specification for a repeatable, seeded decentralized monitoring scenario.
    """
    N: int = 20
    epochs: int = 30
    attack_type: str = "blatant"
    malicious_ratio: float = 0.20
    flaky_ratio: float = 0.20
    role_assignment: Optional[Dict[str, str]] = None
    attack_params: Dict[str, Any] = field(default_factory=dict)
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return {
            "N": self.N,
            "epochs": self.epochs,
            "attack_type": self.attack_type,
            "malicious_ratio": round(float(self.malicious_ratio), 4),
            "flaky_ratio": round(float(self.flaky_ratio), 4),
            "role_assignment": self.role_assignment,
            "attack_params": self.attack_params,
            "seed": int(self.seed),
        }

    def get_scenario_hash(self) -> str:
        """Computes a deterministic 16-hex-character scenario hash for cache keying."""
        raw = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def generate_scenario(
    spec: ScenarioSpec
) -> Tuple[Dict[int, List[Dict]], Dict[str, Dict[str, Any]]]:
    """
    Instantiates a scenario from its specification.
    Returns:
      (reports_by_epoch, labels)
      where:
        reports_by_epoch: Dict[int, List[Dict]] (epoch -> list of report dicts)
        labels: Dict[str, Dict[str, Any]] (node_id -> {role, is_malicious, attack_onset_epoch})
    """
    rng = random.Random(spec.seed)
    node_ids = [f"node_{i}" for i in range(spec.N)]

    # 1. Determine roles if not explicitly assigned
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

        # Order: honest, flaky, malicious
        for i in range(n_honest):
            labels[node_ids[i]] = {"role": "honest", "is_malicious": False, "attack_onset_epoch": None}
        for i in range(n_honest, n_honest + n_flaky):
            labels[node_ids[i]] = {"role": "flaky", "is_malicious": False, "attack_onset_epoch": None}
        for i in range(n_honest + n_flaky, spec.N):
            wake = spec.attack_params.get("wake_epoch", 1)
            if spec.attack_type == "onoff":
                wake = spec.attack_params.get("off_epochs", 5) + 1
            labels[node_ids[i]] = {"role": spec.attack_type, "is_malicious": True, "attack_onset_epoch": wake}

    # 2. Build generator per node
    generators = {}
    colluding_nodes = [nid for nid, lb in labels.items() if lb["role"] == "collusion"]
    collusion_targets = spec.attack_params.get("collusion_targets", [TARGET_URLS[0], TARGET_URLS[1]])

    for i, nid in enumerate(node_ids):
        lb = labels[nid]
        node_seed = spec.seed + (i * 37)
        role = lb["role"]

        if role == "honest":
            gen = ExtendedAttackReportGenerator(
                attack_type="honest", flaky_dropout=0.0, seed=node_seed
            )
        elif role == "flaky":
            flaky_val = spec.attack_params.get("flaky_dropout", rng.uniform(0.15, 0.25))
            gen = ExtendedAttackReportGenerator(
                attack_type="honest", flaky_dropout=flaky_val, seed=node_seed
            )
        elif role == "collusion":
            collusion_params = dict(spec.attack_params)
            collusion_params["collusion_targets"] = collusion_targets
            collusion_params["collusion_group"] = colluding_nodes
            gen = ExtendedAttackReportGenerator(
                attack_type="collusion",
                wake_epoch=lb["attack_onset_epoch"] or 1,
                seed=node_seed,
                attack_params=collusion_params,
            )
        else:
            gen = ExtendedAttackReportGenerator(
                attack_type=role,
                lie_type=spec.attack_params.get("lie_type", "mixed"),
                wake_epoch=lb["attack_onset_epoch"] or 1,
                seed=node_seed,
                attack_params=spec.attack_params,
            )
        generators[nid] = gen

    # 3. Generate report stream across all epochs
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

