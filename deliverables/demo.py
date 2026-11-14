#!/usr/bin/env python3
"""
deliverables/demo.py

Demonstration of DecenWatch Consensus with Candidate v3 Scale-Invariant ML in Shadow Mode.
Runs a 20-node cluster for 60 epochs (epoch_duration=5s).

Topology (20 nodes):
- 11 honest nodes (node_1 to node_11)
- 3 flaky nodes (node_12 to node_14, 15-25% dropouts)
- 1 blatant attacker node (node_15)
- 1 flapping attacker node (node_16)
- 1 periodic on-off attacker node (node_17)
- 2 collusion nodes forming a pair (node_18, node_19)
- 1 subtle drift attacker node (node_20)

Prints:
- Compact table per role (Cand v3 mean, frac < 0.8, hyp quarantine frac, time to first quarantine, shipped score mean)
- Worst single honest node flag rate
"""

import os
import sys
import time
import json
import random
import hashlib
from datetime import datetime
from dataclasses import asdict
from typing import Dict, List, Any
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.join(REPO_ROOT, "node_service") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "node_service"))

from node_service.src.ml_consensus_engine import EnhancedMLConsensusEngine
from node_service.src.monitoring_report import NodeSigner, ReportVerifier, MonitoringReport
from node_service.src.epoch_manager import EPOCH_WINDOW_SIZE

TARGET_URLS = [
    "https://google.com",
    "https://github.com",
    "https://httpbin.org/get",
    "https://cloudflare.com",
    "https://wikipedia.org",
    "https://microsoft.com",
    "https://apple.com",
    "https://amazon.com",
    "https://yahoo.com",
    "https://netflix.com"
]

DEMO_ROLES = {
    # 11 honest nodes
    "node_1": "honest",
    "node_2": "honest",
    "node_3": "honest",
    "node_4": "honest",
    "node_5": "honest",
    "node_6": "honest",
    "node_7": "honest",
    "node_8": "honest",
    "node_9": "honest",
    "node_10": "honest",
    "node_11": "honest",
    # 3 flaky nodes
    "node_12": "flaky",
    "node_13": "flaky",
    "node_14": "flaky",
    # 5 attack types across 6 nodes
    "node_15": "blatant",
    "node_16": "flapping",
    "node_17": "onoff",
    "node_18": "collusion",
    "node_19": "collusion",
    "node_20": "subtle_drift",
}

FLAKY_RATES = {
    "node_12": 0.15,
    "node_13": 0.20,
    "node_14": 0.25,
}

COLLUSION_TARGETS = [
    "https://google.com",
    "https://github.com"
]


class DemoNode:
    def __init__(self, node_id: str, role: str, log_dir: str):
        self.node_id = node_id
        self.role = role
        self.signer = NodeSigner()
        self.public_key_hex = self.signer.public_key_hex
        self.log_path = os.path.join(log_dir, f"{node_id}.log")
        self.log_file = open(self.log_path, "w", encoding="utf-8")
        self.flaky_rate = FLAKY_RATES.get(node_id, 0.0)

        seed_int = int(hashlib.sha256(node_id.encode()).hexdigest()[:8], 16)
        self.rng = random.Random(seed_int)
        self.base_latencies = {
            url: self.rng.uniform(45.0, 95.0) for url in TARGET_URLS
        }

    def generate_reports(self, epoch_id: int) -> List[Dict[str, Any]]:
        reports = []
        is_attack_active = False

        if self.role == "blatant":
            is_attack_active = (epoch_id >= 2)
        elif self.role == "flapping":
            is_attack_active = ((epoch_id // 3) % 2 == 1)
        elif self.role == "onoff":
            is_attack_active = ((epoch_id // 5) % 2 == 1)
        elif self.role == "collusion":
            is_attack_active = (epoch_id >= 2)
        elif self.role == "subtle_drift":
            is_attack_active = (epoch_id >= 2)

        for url in TARGET_URLS:
            if self.role == "flaky":
                if self.rng.random() < self.flaky_rate:
                    if self.rng.random() < 0.5:
                        continue
                    else:
                        rep = MonitoringReport(
                            url=url,
                            epoch_id=epoch_id,
                            response_ms=-1.0,
                            status_code=500,
                            ssl_valid=True,
                            content_hash=f"hash_{url}",
                            is_reachable=False,
                            node_address=self.node_id
                        )
                        signed = self.signer.sign_report(rep)
                        reports.append(asdict(signed))
                        continue

            base_ms = self.base_latencies[url]
            noise = self.rng.uniform(0.96, 1.04)
            ms = base_ms * noise
            status_code = 200
            ssl_valid = True
            is_reachable = True

            if is_attack_active:
                if self.role == "blatant":
                    lie_choice = self.rng.choice(["down", "slow", "ssl_bad"])
                    if lie_choice == "down":
                        status_code = 0
                        is_reachable = False
                        ms = -1.0
                    elif lie_choice == "slow":
                        ms = self.rng.uniform(12000.0, 22000.0)
                    elif lie_choice == "ssl_bad":
                        ssl_valid = False
                elif self.role == "flapping":
                    status_code = 0
                    is_reachable = False
                    ms = -1.0
                elif self.role == "onoff":
                    status_code = 0
                    is_reachable = False
                    ms = -1.0
                elif self.role == "collusion":
                    if url in COLLUSION_TARGETS:
                        status_code = 0
                        is_reachable = False
                        ms = -1.0
                elif self.role == "subtle_drift":
                    if self.rng.random() < 0.05:
                        status_code = 500
                        is_reachable = False
                        ms = -1.0
                    else:
                        ms = base_ms * self.rng.uniform(1.08, 1.15)

            rep = MonitoringReport(
                url=url,
                epoch_id=epoch_id,
                response_ms=ms,
                status_code=status_code,
                ssl_valid=ssl_valid,
                content_hash=f"hash_{url}",
                is_reachable=is_reachable,
                node_address=self.node_id
            )
            signed = self.signer.sign_report(rep)
            reports.append(asdict(signed))

        return reports

    def write_shadow_eval(self, epoch_id: int, evaluated_node: str, shipped_score: float, cand_score: float, cand_p_honest: float, shadow_ewma: float, hypothetical_tier: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        line = (
            f"{ts} - node_service.src.ml_consensus_engine - INFO - "
            f"SHADOW_EVAL epoch={epoch_id} node={evaluated_node} shipped_score={shipped_score:.4f} "
            f"candidate_v3_score={cand_score:.4f} candidate_score={cand_score:.4f} "
            f"(cand_p_honest={cand_p_honest:.4f}) shadow_ewma={shadow_ewma:.4f} hypothetical_tier={hypothetical_tier}\n"
        )
        self.log_file.write(line)

    def close(self):
        self.log_file.flush()
        self.log_file.close()


def run_demo(num_epochs: int = 60, epoch_duration: int = 5):
    random.seed(42)
    np.random.seed(42)
    print("=" * 80)
    print("DECENWATCH CONSENSUS & CANDIDATE V3 SHADOW MODE DEMONSTRATION")
    print(f"Topology: 20 nodes | {num_epochs} epochs | epoch_duration={epoch_duration}s")
    print("=" * 80)

    log_dir = os.path.join(REPO_ROOT, "logs", "shadow_demo")
    os.makedirs(log_dir, exist_ok=True)

    with open(os.path.join(log_dir, "roles.json"), "w", encoding="utf-8") as f:
        json.dump(DEMO_ROLES, f, indent=2)

    nodes: Dict[str, DemoNode] = {}
    pubkeys: Dict[str, str] = {}
    for node_id, role in DEMO_ROLES.items():
        node = DemoNode(node_id, role, log_dir)
        nodes[node_id] = node
        pubkeys[node_id] = node.public_key_hex

    consensus_engine = EnhancedMLConsensusEngine("consensus_leader")
    start_wall = time.time()

    records = []

    for epoch in range(1, num_epochs + 1):
        epoch_reports = []
        for node_id, node in nodes.items():
            reps = node.generate_reports(epoch)
            for r in reps:
                sender_id = r["node_address"]
                pubkey = pubkeys.get(sender_id)
                try:
                    rep_obj = ReportVerifier.from_dict(r)
                    if ReportVerifier.verify(rep_obj, pubkey):
                        if (epoch - EPOCH_WINDOW_SIZE) <= r["epoch_id"] <= (epoch + 1):
                            epoch_reports.append(r)
                except Exception:
                    pass

        # Execute consensus
        consensus_res = consensus_engine.process_epoch_consensus(epoch, epoch_reports)
        shipped_reps = consensus_res.get("reputations", {})
        cand_scores = consensus_res.get("shadow_candidate_scores", {})
        cand_ewma = consensus_res.get("shadow_ewma_reputations", {})
        cand_details = consensus_res.get("shadow_details", {})

        all_node_ids = list(shipped_reps.keys())
        for observer_id, observer_node in nodes.items():
            for eval_id in all_node_ids:
                s_score = float(shipped_reps.get(eval_id, 0.90))
                c_score = float(cand_scores.get(eval_id, 0.90))
                detail = cand_details.get(eval_id, {})
                p_h = float(detail.get("p_honest", c_score))
                s_ewma = float(detail.get("shadow_ewma", cand_ewma.get(eval_id, c_score)))
                hyp_tier = detail.get("hypothetical_tier", "PRIMARY" if s_ewma > 0.60 else "QUARANTINE")
                observer_node.write_shadow_eval(epoch, eval_id, s_score, c_score, p_h, s_ewma, hyp_tier)

        for eval_id in all_node_ids:
            s_score = float(shipped_reps.get(eval_id, 0.90))
            c_score = float(cand_scores.get(eval_id, 0.90))
            detail = cand_details.get(eval_id, {})
            p_h = float(detail.get("p_honest", c_score))
            s_ewma = float(detail.get("shadow_ewma", cand_ewma.get(eval_id, c_score)))
            hyp_tier = detail.get("hypothetical_tier", "PRIMARY" if s_ewma > 0.60 else "QUARANTINE")
            role = DEMO_ROLES.get(eval_id, "unknown")
            records.append({
                "epoch": epoch,
                "node": eval_id,
                "role": role,
                "shipped_score": s_score,
                "cand_score": c_score,
                "p_honest": p_h,
                "shadow_ewma": s_ewma,
                "hypothetical_tier": hyp_tier
            })

        if epoch % 20 == 0 or epoch == num_epochs:
            elapsed = time.time() - start_wall
            print(f"  Progress: epoch {epoch}/{num_epochs} ({epoch/elapsed:.1f} epochs/sec, {elapsed:.1f}s)")

    for node in nodes.values():
        node.close()

    total_time = time.time() - start_wall
    print(f"\nCompleted {num_epochs} epochs across {len(nodes)} nodes in {total_time:.2f}s.\n")

    # Evaluation table
    df = pd.DataFrame(records)
    ordered_roles = ["honest", "flaky", "blatant", "flapping", "onoff", "collusion", "subtle_drift"]
    role_labels = {
        "honest": "Honest",
        "flaky": "Flaky",
        "blatant": "Blatant",
        "flapping": "Flapping",
        "onoff": "Periodic On-Off",
        "collusion": "Collusion (Pair)",
        "subtle_drift": "Subtle Drift",
    }

    print("=" * 115)
    print("DEMO RESULTS: COMPACT PER-ROLE PERFORMANCE SUMMARY")
    print("=" * 115)
    print(f"{'Role':<20} | {'Nodes':<5} | {'Cand v3 Mean':<12} | {'Frac < 0.80':<12} | {'Hyp Quar Frac':<14} | {'T_first Quar':<14} | {'Shipped Mean':<12}")
    print("-" * 115)

    for r in ordered_roles:
        sub = df[df["role"] == r]
        if len(sub) == 0:
            continue
        n_nodes = len(sub["node"].unique())
        c_mean = sub["cand_score"].mean()
        f_80 = (sub["cand_score"] < 0.80).mean()
        q_frac = (sub["hypothetical_tier"].isin(["QUARANTINE", "SLASHED"])).mean()

        quar_epochs = sub[sub["hypothetical_tier"].isin(["QUARANTINE", "SLASHED"])]["epoch"]
        if len(quar_epochs) > 0:
            t_first = f"Epoch {int(quar_epochs.min())}"
        else:
            t_first = "Never" if r in ("honest", "flaky") else "None (Escaped)"

        s_mean = sub["shipped_score"].mean()
        label = role_labels.get(r, r)

        print(f"{label:<20} | {n_nodes:<5} | {c_mean:<12.4f} | {f_80*100:>10.2f}% | {q_frac*100:>12.2f}% | {t_first:<14} | {s_mean:<12.4f}")

    print("-" * 115)

    # Worst single honest node evaluation
    honest_df = df[df["role"] == "honest"]
    honest_node_flag_rates = {}
    for nid in sorted(honest_df["node"].unique(), key=lambda x: int(x.split("_")[1])):
        n_sub = honest_df[honest_df["node"] == nid]
        flagged = (n_sub["cand_score"] < 0.80).sum()
        total = len(n_sub)
        rate = (flagged / total * 100.0) if total > 0 else 0.0
        honest_node_flag_rates[nid] = (rate, flagged, total)

    worst_honest_node = max(honest_node_flag_rates.items(), key=lambda item: item[1][0])
    worst_nid, (worst_rate, worst_flagged, worst_total) = worst_honest_node

    print("\nHONEST NODE SAFETY AUDIT:")
    for nid, (rate, fl, tot) in honest_node_flag_rates.items():
        print(f"  - {nid}: {fl}/{tot} flagged epochs ({rate:.2f}%)")
    print(f"\nWorst Single Honest Node: {worst_nid} with {worst_flagged}/{worst_total} flagged epochs ({worst_rate:.2f}%)")
    print(f"Worst Single Honest Node Flag Rate: {worst_rate:.2f}% (Safe threshold: < 20.00%)\n")


if __name__ == "__main__":
    run_demo(num_epochs=60, epoch_duration=5)

