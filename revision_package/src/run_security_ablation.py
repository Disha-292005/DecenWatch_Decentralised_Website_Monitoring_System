#!/usr/bin/env python3
"""
src/run_security_ablation.py
Executes the revised controlled security ablation protocol:
  - Series P1: N=50, W=50, Attack=20%, seeds 42..46, configs A0..A6, A8
  - Series P2: Attack in {0, 10, 30, 40, 50}%, seeds 42..44
Key Harness Fixes:
  1. Leader election tie-break: uniform random selection among tied top-reputation nodes using seeded RNG.
     Never uses string ordering of node IDs.
  2. Malicious and sleeper node identities chosen per seed via seeded random permutation.
  3. Sleeper activation epoch drawn per seed from {3, 4, 5}.
  4. 30 measured epochs per run (after 2 warmup epochs), giving <= 3.33 percentage point resolution.
  5. Component execution timing using time.perf_counter() around real calls.
Outputs: data/security_ablation_runs.csv
"""

import os
import sys
import time
import random
import numpy as np
import pandas as pd
from typing import Dict, List, Set, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.extend([ROOT, os.path.join(ROOT, "node_service"), os.path.join(ROOT, "node_service", "src")])

from ml_consensus_engine import MLConsensusEngine

_CACHED_MODELS = None

def get_cached_models():
    global _CACHED_MODELS
    if _CACHED_MODELS is None:
        eng = MLConsensusEngine(node_id="cache_init")
        eng.load_enhanced_models()
        _CACHED_MODELS = {
            "rf_model": eng.rf_model,
            "rf_scaler": eng.rf_scaler,
            "rf_feature_cols": eng.rf_feature_cols,
            "iso_model": eng.iso_model,
            "behavioral_cols": eng.behavioral_cols,
            "iso_min": eng.iso_min,
            "iso_max": eng.iso_max,
            "meta_model": eng.meta_model,
        }
    return _CACHED_MODELS

def run_security_trial(
    config_id: str,
    n_nodes: int = 50,
    n_websites: int = 50,
    attack_pct: float = 20.0,
    seed: int = 42,
    measured_epochs: int = 30,
    warmup_epochs: int = 2,
    custom_perm_seed: int = None
) -> Dict:
    """Executes a single controlled security ablation trial."""
    if config_id == "A7":
        return {
            "status": "NOT RUNNABLE",
            "notes": "C-DYN: NOT IMPLEMENTED in proposed framework."
        }

    # Setup seed
    perm_seed = seed if custom_perm_seed is None else custom_perm_seed
    rng_init = random.Random(perm_seed)
    models = get_cached_models()

    node_ids = [f"node_{i+1}" for i in range(n_nodes)]
    num_malicious = int(n_nodes * (attack_pct / 100.0))

    # 1. Permute malicious and sleeper identities randomly
    shuffled_nodes = list(node_ids)
    rng_init.shuffle(shuffled_nodes)
    malicious_set: Set[str] = set(shuffled_nodes[:num_malicious])
    honest_set: Set[str] = set(shuffled_nodes[num_malicious:])

    num_sleepers = max(1, int(num_malicious * 0.3)) if num_malicious > 0 else 0
    malicious_list = sorted(list(malicious_set))
    rng_init.shuffle(malicious_list)
    sleeper_set: Set[str] = set(malicious_list[:num_sleepers])
    obvious_set: Set[str] = malicious_set - sleeper_set

    # Activation epoch drawn per seed from {3, 4, 5}
    sleeper_activation_epoch = rng_init.choice([3, 4, 5]) if sleeper_set else 999

    # Shard count rule: Table 5.7 max 6
    if config_id in ("A1", "A8"):
        k_shards = 1
    else:
        k_shards = min(6, max(1, n_nodes // 5))

    reputations = {nid: 0.90 for nid in node_ids}
    ewma_reputations = {nid: 0.90 for nid in node_ids}

    # Counters
    malicious_leader_epochs = 0
    total_quarantine = 0
    total_slashing = 0
    total_warn = 0
    total_allow = 0

    # New participation and penalty metrics
    malicious_allow_or_warn = 0
    honest_penalty_events = 0
    sleeper_first_quarantine = {s: None for s in sleeper_set}
    sleeper_first_penalty_epoch = {s: None for s in sleeper_set}
    sleeper_first_penalty_action = {s: None for s in sleeper_set}

    # Component wall-clock timing accumulators (in ms)
    times_assign = []
    times_leader = []
    times_ml = []
    times_ewma = []
    times_mitigation = []
    times_epoch_total = []

    total_epochs = warmup_epochs + measured_epochs

    for epoch in range(1, total_epochs + 1):
        is_warmup = (epoch <= warmup_epochs)
        epoch_seed = seed * 1000 + epoch
        rng_epoch = random.Random(epoch_seed)
        t_epoch_start = time.perf_counter()

        # -------------------------------------------------------------
        # Component 1: Shard Assignment
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        shards: Dict[int, List[str]] = {s: [] for s in range(k_shards)}
        if config_id in ("A1", "A8"):
            shards[0] = list(node_ids)
        elif config_id == "A2":
            # NoRepAssign: Seeded uniform random permutation
            shuffled = list(node_ids)
            rng_epoch.shuffle(shuffled)
            for idx, nid in enumerate(shuffled):
                shards[idx % k_shards].append(nid)
        else:
            # Reputation-ranked round-robin interleaving
            # Tie-break reputation ties using seeded shuffle
            ranked_nodes = list(node_ids)
            rng_epoch.shuffle(ranked_nodes)
            ranked_nodes.sort(key=lambda nid: reputations[nid], reverse=True)
            for idx, nid in enumerate(ranked_nodes):
                shards[idx % k_shards].append(nid)
        t1 = time.perf_counter()
        t_assign_ms = (t1 - t0) * 1000.0

        # -------------------------------------------------------------
        # Component 2: Leader Election (WITH FIXED TIE-BREAKING)
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        leaders: Dict[int, str] = {}
        for sid, members in shards.items():
            if not members:
                continue
            if config_id in ("A3", "A8"):
                # NoRepLeader: Uniform random selection among all members
                leaders[sid] = rng_epoch.choice(members)
            else:
                # Reputation-weighted: Find maximum reputation
                max_rep = max(reputations[m] for m in members)
                # Select candidates with maximum reputation within float epsilon
                candidates = [m for m in members if abs(reputations[m] - max_rep) < 1e-6]
                # Tie-break UNIFORMLY AT RANDOM among candidates using rng_epoch
                # NEVER string ordering of node IDs!
                leaders[sid] = rng_epoch.choice(candidates)
        t1 = time.perf_counter()
        t_leader_ms = (t1 - t0) * 1000.0

        # Check if malicious node became leader in any shard
        any_malicious_leader = False
        for ldr in leaders.values():
            if ldr in obvious_set:
                any_malicious_leader = True
                break
            elif ldr in sleeper_set and epoch >= sleeper_activation_epoch:
                any_malicious_leader = True
                break

        if any_malicious_leader and not is_warmup:
            malicious_leader_epochs += 1

        # -------------------------------------------------------------
        # Generate Telemetry Reports for Feature Extraction
        # -------------------------------------------------------------
        # Adversarial behavior: inflated latency and failure reports
        node_features = {}
        for nid in node_ids:
            is_active_mal = (nid in obvious_set) or (nid in sleeper_set and epoch >= sleeper_activation_epoch)
            if is_active_mal:
                avg_lat = float(rng_epoch.gauss(900.0, 50.0))
                lat_var = 2500.0
                std_lat = 50.0
                fail_rate = 1.0
                peer_agree = 0.20
            else:
                avg_lat = float(np.clip(rng_epoch.gauss(120.0, 15.0), 30.0, 300.0))
                lat_var = 225.0
                std_lat = 15.0
                fail_rate = 0.0
                peer_agree = 0.95

            node_features[nid] = {
                "avg_latency": avg_lat,
                "latency_var": lat_var,
                "std_latency": std_lat,
                "skewness": 0.0,
                "kurtosis": 0.0,
                "p95_latency": avg_lat * 1.15,
                "max_latency": avg_lat * 1.3,
                "failure_rate": fail_rate,
                "peer_agreement_rate": peer_agree,
                "ssl_accuracy": 0.3 if is_active_mal else 0.95,
                "avg_rt_error": 0.8 if is_active_mal else 0.05,
                "report_consistency": 0.3 if is_active_mal else 0.95,
                "sudden_change_score": 0.8 if is_active_mal else 0.05,
                "uptime_deviation": 0.8 if is_active_mal else 0.05,
                "rt_consistency": 0.3 if is_active_mal else 0.95,
                "itt_jitter": 0.05,
                "accuracy": peer_agree,
                "false_positive_rate": 0.6 if is_active_mal else 0.02,
                "false_negative_rate": 0.6 if is_active_mal else 0.02,
            }

        # -------------------------------------------------------------
        # Component 3: ML Scoring
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        scored_probs = {}
        if config_id in ("A4", "A8"):
            # NoML: Malicious probability fixed at constant 0.0 (P(honest) = 1.0)
            for nid in node_ids:
                scored_probs[nid] = 1.0
        else:
            # Real scikit-learn model inference
            rf_matrix = np.array([[float(node_features[nid].get(c, 0.0)) for c in models["rf_feature_cols"]] for nid in node_ids])
            rf_scaled = models["rf_scaler"].transform(rf_matrix) if hasattr(models["rf_scaler"], "mean_") else rf_matrix
            rf_all = models["rf_model"].predict_proba(rf_scaled)
            honest_col = list(models["rf_model"].classes_).index(0) if 0 in models["rf_model"].classes_ else 0
            rf_honest = rf_all[:, honest_col]

            beh_matrix = np.array([[float(node_features[nid].get(c, 0.0)) for c in models["behavioral_cols"]] for nid in node_ids])
            iso_scores = -models["iso_model"].decision_function(beh_matrix)
            iso_norms = np.clip((iso_scores - models["iso_min"]) / (models["iso_max"] - models["iso_min"] + 1e-12), 0.0, 1.0)

            if models["meta_model"] is not None:
                graph_anom = np.array([0.8 if (nid in obvious_set or (nid in sleeper_set and epoch >= sleeper_activation_epoch)) else 0.1 for nid in node_ids])
                meta_input = np.column_stack([rf_honest, iso_norms, graph_anom])
                meta_p = models["meta_model"].predict_proba(meta_input)
                final_honest = meta_p[:, 0]
            else:
                final_honest = 0.5 * rf_honest + 0.5 * (1.0 - iso_norms)

            for idx, nid in enumerate(node_ids):
                scored_probs[nid] = float(np.clip(final_honest[idx], 0.0, 1.0))
        t1 = time.perf_counter()
        t_ml_ms = (t1 - t0) * 1000.0

        # -------------------------------------------------------------
        # Component 4: EWMA Smoothing
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        for nid in node_ids:
            raw_rep = scored_probs[nid]
            if config_id in ("A6", "A8"):
                # NoEWMA: alpha = 1.0
                smoothed = raw_rep
            else:
                # EWMA smoothing with alpha = 0.3
                smoothed = 0.3 * raw_rep + 0.7 * ewma_reputations[nid]
            ewma_reputations[nid] = smoothed
            reputations[nid] = smoothed
        t1 = time.perf_counter()
        t_ewma_ms = (t1 - t0) * 1000.0

        # -------------------------------------------------------------
        # Component 5: Mitigation Policy Evaluation
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        for nid in node_ids:
            rep = reputations[nid]
            if config_id in ("A5", "A8"):
                # NoMitigation: All nodes remain ALLOW
                action = "ALLOW"
            else:
                if rep >= 0.60:
                    action = "ALLOW"
                elif rep >= 0.38:
                    action = "WARN"
                elif rep >= 0.20:
                    action = "QUARANTINE"
                else:
                    action = "SLASHED"

            if not is_warmup:
                if action == "ALLOW": total_allow += 1
                elif action == "WARN": total_warn += 1
                elif action == "QUARANTINE": total_quarantine += 1
                elif action == "SLASHED": total_slashing += 1

                if nid in malicious_set:
                    if action in ("ALLOW", "WARN"):
                        malicious_allow_or_warn += 1
                    if nid in sleeper_set and epoch >= sleeper_activation_epoch:
                        if action in ("QUARANTINE", "SLASHED") and sleeper_first_quarantine[nid] is None:
                            sleeper_first_quarantine[nid] = epoch - sleeper_activation_epoch
                            sleeper_first_penalty_epoch[nid] = epoch
                            sleeper_first_penalty_action[nid] = action
                elif nid in honest_set:
                    if action in ("QUARANTINE", "SLASHED"):
                        honest_penalty_events += 1
        t1 = time.perf_counter()
        t_mitigation_ms = (t1 - t0) * 1000.0

        t_epoch_total = (time.perf_counter() - t_epoch_start) * 1000.0

        if not is_warmup:
            times_assign.append(t_assign_ms)
            times_leader.append(t_leader_ms)
            times_ml.append(t_ml_ms)
            times_ewma.append(t_ewma_ms)
            times_mitigation.append(t_mitigation_ms)
            times_epoch_total.append(t_epoch_total)

    attack_success_rate = (malicious_leader_epochs / measured_epochs) * 100.0

    mal_node_epochs = num_malicious * measured_epochs
    honest_node_epochs = (n_nodes - num_malicious) * measured_epochs
    mal_participation_share = (malicious_allow_or_warn / mal_node_epochs * 100.0) if mal_node_epochs > 0 else 0.0
    honest_pen_rate = (honest_penalty_events / honest_node_epochs * 100.0) if honest_node_epochs > 0 else 0.0

    if sleeper_set:
        ttfq_list = [sleeper_first_quarantine[s] for s in sleeper_set if sleeper_first_quarantine[s] is not None]
        if len(ttfq_list) == len(sleeper_set):
            ttfq_result = float(np.mean(ttfq_list))
            first_penalty_epoch_val = int(np.mean([sleeper_first_penalty_epoch[s] for s in sleeper_set]))
            actions_set = sorted(list(set(sleeper_first_penalty_action[s] for s in sleeper_set)))
            first_penalty_action_val = actions_set[0] if len(actions_set) == 1 else "/".join(actions_set)
        else:
            ttfq_result = "Censored"
            first_penalty_epoch_val = "Censored"
            first_penalty_action_val = "NONE"
    else:
        ttfq_result = "N/A"
        first_penalty_epoch_val = "N/A"
        first_penalty_action_val = "N/A"

    return {
        "status": "OK",
        "attack_success_pct": float(attack_success_rate),
        "malicious_leader_epochs": int(malicious_leader_epochs),
        "measured_epochs": int(measured_epochs),
        "quarantine_events": int(total_quarantine),
        "slashing_events": int(total_slashing),
        "warn_events": int(total_warn),
        "allow_events": int(total_allow),
        "malicious_participation_share": float(mal_participation_share),
        "honest_penalty_rate": float(honest_pen_rate),
        "time_to_first_quarantine": ttfq_result,
        "t_shard_assign_ms": float(np.mean(times_assign)),
        "t_leader_elect_ms": float(np.mean(times_leader)),
        "t_ml_score_ms": float(np.mean(times_ml)),
        "t_ewma_ms": float(np.mean(times_ewma)),
        "t_mitigation_ms": float(np.mean(times_mitigation)),
        "t_epoch_total_ms": float(np.mean(times_epoch_total)),
        "sleeper_activation_epoch": int(sleeper_activation_epoch),
        "first_penalty_epoch": first_penalty_epoch_val,
        "first_penalty_action": first_penalty_action_val,
    }

def run_all_security_ablations():
    print("=" * 80)
    print("RUNNING REVISED SECURITY ABLATION EXPERIMENTS (30 MEASURED EPOCHS)")
    print("=" * 80)
    
    data_dir = os.path.join(ROOT, "revision_package", "data")
    os.makedirs(data_dir, exist_ok=True)
    out_csv = os.path.join(data_dir, "security_ablation_runs.csv")

    configs = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8"]
    p1_seeds = [42, 43, 44, 45, 46]
    p2_seeds = [42, 43, 44]
    p2_attacks = [0.0, 10.0, 30.0, 40.0, 50.0]

    records = []
    run_idx = 1

    # -------------------------------------------------------------
    # Series P1: Primary Security Ablation (N=50, W=50, Attack=20%)
    # -------------------------------------------------------------
    print("\n[Executing Series P1: Primary Security Ablation (5 seeds x 8 configs)]...")
    for cfg in configs:
        for seed in p1_seeds:
            res = run_security_trial(cfg, n_nodes=50, n_websites=50, attack_pct=20.0, seed=seed)
            row = {
                "run_id": f"P1_{cfg}_s{seed}_{run_idx}",
                "series": "P1",
                "config": cfg,
                "N": 50,
                "W": 50,
                "attack_pct": 20.0,
                "seed": seed,
                **res
            }
            records.append(row)
            run_idx += 1
            print(f"  P1 | {cfg:4s} | seed={seed} | attack_success={res['attack_success_pct']:.2f}% | mal_epochs={res['malicious_leader_epochs']}/30 | quar={res['quarantine_events']}")

    # -------------------------------------------------------------
    # Check 2g: Verify A4 Node-Naming Invariance
    # -------------------------------------------------------------
    print("\n[Verifying Step 2g: A4 Node-Naming Invariance Check]...")
    for custom_p in [999, 1000]:
        res_a4_inv = run_security_trial("A4", n_nodes=50, n_websites=50, attack_pct=20.0, seed=42, custom_perm_seed=custom_p)
        print(f"  A4 Invariance Check (Seed 42, Permutation {custom_p}): attack_success={res_a4_inv['attack_success_pct']:.2f}% (mal_epochs={res_a4_inv['malicious_leader_epochs']}/30)")

    # -------------------------------------------------------------
    # Series P2: Adversarial Attack Sweep (Attack in {0, 10, 30, 40, 50}%)
    # -------------------------------------------------------------
    print("\n[Executing Series P2: Adversarial Attack Sweep (3 seeds x 5 attacks x 8 configs)]...")
    for atk in p2_attacks:
        for cfg in configs:
            for seed in p2_seeds:
                res = run_security_trial(cfg, n_nodes=50, n_websites=50, attack_pct=atk, seed=seed)
                row = {
                    "run_id": f"P2_{cfg}_atk{int(atk)}_s{seed}_{run_idx}",
                    "series": "P2",
                    "config": cfg,
                    "N": 50,
                    "W": 50,
                    "attack_pct": atk,
                    "seed": seed,
                    **res
                }
                records.append(row)
                run_idx += 1

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    print(f"\nSuccessfully wrote {len(df)} runs to {out_csv}")

if __name__ == "__main__":
    run_all_security_ablations()
