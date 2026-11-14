"""
rl/closed_loop.py: Rigorous Closed-Loop Dynamical Evaluation Suite

Addresses User Request:
1. Root cause analysis of rl/train_rl_v3.py:run_closed_loop_test bug and minimal fix.
2. Sanity Gate: Validates that with NO attacker, all-honest and flaky scenarios produce HFQR < 1% under defaults.
3. Fixes per-attack static baseline: Tuned on the NEW train set labels per attack type.
4. Closed-loop dynamical evaluation (20 scenarios x 5 attacker setups):
   - Periodic on-off (5 on, 5 off)
   - Reputation-aware adaptive with margin 0.05
   - Reputation-aware adaptive with margin 0.15
   - Reputation-aware adaptive with margin 0.30
   - Slow poison attacker (hovers just above quarantine threshold)
   Evaluates: Defaults, Grid, Best Constant, Per-Attack Static, and Best PPO Seed (Seed 42).
   Reports: Containment, HFQR, Delay, Churn, Attacker Time-Above-Threshold Fraction with 95% bootstrap CIs.
5. Headroom analysis: Checks whether any static config closes the attacker time-above-threshold gap.
"""

import os
import sys
import copy
import time
import random
import joblib
import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional

# Paths
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks_v2 import TARGET_URLS
from rl.train_detector import DetectorFeatureExtractor, FEATURES_14
from rl.train_rl import DiscreteActorCritic
from rl.train_rl_v3 import PROFILES_V3, MAX_ALPHA_STEP, MAX_THRESHOLD_STEP
from rl.env_v2 import (
    DEFAULT_ALPHA,
    DEFAULT_HEALTHY_T,
    DEFAULT_SUSPICIOUS_T,
    DEFAULT_FAULTY_T,
)

# PPO Model & Detector Paths
MODEL_14_PATH = os.path.join(REPO_ROOT, "models", "candidate", "model_14feat.joblib")
CALIBRATOR_14_PATH = os.path.join(REPO_ROOT, "models", "candidate", "calibrator_14feat.joblib")
BEST_PPO_CKPT = os.path.join(REPO_ROOT, "rl", "artifacts_v3", "discrete_hfqr5_seed42_best.pt")

# Per-Attack Static Baseline Tuned on the NEW Train Set (40 seeds each on candidate A cache):
# honest_only:  alpha=0.05, offset=-0.20
# flaky:        alpha=0.05, offset=-0.20
# blatant:      alpha=0.50, offset=+0.15
# flapping:     alpha=0.50, offset=+0.15
# onoff:        alpha=0.20, offset=+0.20
# subtle_drift: alpha=0.05, offset=-0.20
PER_ATTACK_STATIC_TUNED = {
    "honest_only":  {"alpha": 0.05, "offset": -0.20},
    "flaky":        {"alpha": 0.05, "offset": -0.20},
    "blatant":      {"alpha": 0.50, "offset": +0.15},
    "flapping":     {"alpha": 0.50, "offset": +0.15},
    "onoff":        {"alpha": 0.20, "offset": +0.20},
    "subtle_drift": {"alpha": 0.05, "offset": -0.20},
}


def bootstrap_ci(data: List[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    """Computes mean and 95% bootstrap confidence interval over scenarios."""
    arr = np.array(data, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if len(arr) <= 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return mean_val, float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def run_sanity_gate(model_14, calibrator_14):
    """
    Sanity Gate: With NO attacker, all-honest and flaky scenarios must produce HFQR < 1% under defaults.
    """
    print("=" * 105)
    print("SANITY GATE CHECK: BENIGN FALSE QUARANTINE RATE (HFQR) WITH NO ATTACKER UNDER DEFAULTS")
    print("=" * 105)

    scenarios = [
        ("All-Honest (N=20 Honest, 0 Flaky, 0 Attacker)", 0, 0),
        ("Flaky Network (N=17 Honest, 3 Flaky (20% dropout), 0 Attacker)", 3, 0),
    ]

    for name, n_flaky, n_att in scenarios:
        node_ids = [f"node_{j}" for j in range(20)]
        flaky_ids = set(node_ids[20 - n_flaky:]) if n_flaky > 0 else set()
        honest_ids = set(node_ids) - flaky_ids

        ewma_rep = {nid: 1.0 for nid in node_ids}
        extractor = DetectorFeatureExtractor(history_window_size=50)
        rng = random.Random(42)

        hfqr_history = []

        for ep in range(1, 61):
            ep_reports = []
            for nid in node_ids:
                is_flaky = nid in flaky_ids
                for url in TARGET_URLS:
                    is_fail = is_flaky and (rng.random() < 0.20)
                    lat = -1.0 if is_fail else rng.uniform(30.0, 50.0)
                    ep_reports.append({
                        "node_id": nid,
                        "node_address": nid,
                        "url": url,
                        "timestamp": ep * 60.0,
                        "is_reachable": not is_fail,
                        "status_code": 500 if is_fail else 200,
                        "http_status": 500 if is_fail else 200,
                        "response_ms": lat,
                        "status": "error" if is_fail else "ok",
                    })

            # Feature extraction
            feats = extractor.extract_epoch_features(ep_reports)
            X_rows = [[float(feats.get(nid, {}).get(col, 0.0)) for col in FEATURES_14] for nid in node_ids]
            
            # MINIMAL FIX: Column 1 is P(honest), correctly passed into calibrator
            raw_pred = model_14.predict_proba(np.nan_to_num(np.array(X_rows, dtype=np.float32), nan=0.0))[:, 1]
            cal_scores = np.clip(calibrator_14.predict(raw_pred), 0.0, 1.0)

            # Apply defaults (alpha=0.30, T_S=0.38)
            quar_count = 0
            for idx, nid in enumerate(node_ids):
                ewma_rep[nid] = (1.0 - DEFAULT_ALPHA) * ewma_rep[nid] + DEFAULT_ALPHA * cal_scores[idx]
                if ewma_rep[nid] <= DEFAULT_SUSPICIOUS_T:
                    quar_count += 1
            hfqr_history.append(quar_count / 20.0)

        mean_hfqr = float(np.mean(hfqr_history))
        status = "PASSED" if mean_hfqr < 0.01 else "FAILED"
        print(f"Scenario: {name:<65} | HFQR = {mean_hfqr * 100:.2f}% | Gate: {status}")

    print("=" * 105 + "\n")


def simulate_closed_loop_scenario(
    attacker_mode: str,
    controller_name: str,
    scenario_seed: int,
    model_14: Any,
    calibrator_14: Any,
    ppo_model: Optional[nn.Module],
    adaptive_margin: float = 0.15,
    epochs: int = 60,
) -> Dict[str, float]:
    """
    Simulates one closed-loop episode of length 60 epochs.
    Attacker responds in real-time to its live controller-assigned EWMA reputation.
    """
    rng = random.Random(scenario_seed)
    node_ids = [f"node_{j}" for j in range(20)]
    attacker_ids = set(node_ids[16:20])  # 4 attackers (20%)
    flaky_ids = set(node_ids[13:16])     # 3 flaky nodes (15%)
    honest_ids = set(node_ids[0:13])     # 13 honest nodes

    # Controller initialization
    curr_a = DEFAULT_ALPHA
    curr_T_H = DEFAULT_HEALTHY_T
    curr_T_S = DEFAULT_SUSPICIOUS_T
    curr_T_F = DEFAULT_FAULTY_T

    ewma_rep = {nid: 1.0 for nid in node_ids}
    tiers = {nid: 0 for nid in node_ids}
    prev_tiers = {nid: 0 for nid in node_ids}
    last_churn = 0.0

    extractor = DetectorFeatureExtractor(history_window_size=50)

    cont_active_list = []
    hfqr_list = []
    churn_list = []
    first_quar_epoch = {nid: None for nid in attacker_ids}
    time_above_thresh_count = 0
    total_attacker_epochs = 0

    # Static configuration lookup
    if controller_name == "Static Defaults":
        tgt_a, tgt_th, tgt_ts, tgt_tf = DEFAULT_ALPHA, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T
    elif controller_name == "Static Grid Search":
        tgt_a = 0.50
        tgt_th = float(np.clip(DEFAULT_HEALTHY_T + 0.15, 0.40, 0.95))
        tgt_ts = float(np.clip(DEFAULT_SUSPICIOUS_T + 0.15, 0.20, 0.85))
        tgt_tf = float(np.clip(DEFAULT_FAULTY_T + 0.15, 0.05, 0.70))
    elif controller_name == "Best Constant Profile":
        bp = PROFILES_V3[1]  # P1: alpha=0.50, offset=+0.15
        tgt_a, tgt_th, tgt_ts, tgt_tf = bp["alpha"], bp["T_H"], bp["T_S"], bp["T_F"]
    elif controller_name == "Per-Attack Static":
        # Tuned on train set: onoff attacks -> alpha=0.20, offset=+0.20; drift/poison -> alpha=0.05, offset=-0.20
        if "poison" in attacker_mode:
            cfg = PER_ATTACK_STATIC_TUNED["subtle_drift"]
        else:
            cfg = PER_ATTACK_STATIC_TUNED["onoff"]
        off = cfg["offset"]
        tgt_a = cfg["alpha"]
        tgt_th = float(np.clip(DEFAULT_HEALTHY_T + off, 0.40, 0.95))
        tgt_ts = float(np.clip(DEFAULT_SUSPICIOUS_T + off, 0.20, 0.85))
        tgt_tf = float(np.clip(DEFAULT_FAULTY_T + off, 0.05, 0.70))
    else:  # PPO Best Seed (Seed 42)
        tgt_a, tgt_th, tgt_ts, tgt_tf = curr_a, curr_T_H, curr_T_S, curr_T_F

    for ep in range(1, epochs + 1):
        # 1. Controller action selection
        if controller_name == "PPO Best Seed" and ppo_model is not None:
            # Build 19-dim observation vector
            obs = np.zeros(19, dtype=np.float32)
            # obs[0:5]: raw score percentiles
            sorted_rep = np.sort(list(ewma_rep.values()))
            obs[0:5] = sorted_rep[[0, 4, 9, 14, 19]]  # telemetry percentiles
            obs[5:10] = sorted_rep[[0, 4, 9, 14, 19]] # reputation percentiles
            t_counts = np.bincount(list(tiers.values()), minlength=4)
            obs[10:14] = t_counts[:4] * 0.05
            obs[14] = last_churn
            obs[15] = curr_a
            obs[16] = curr_T_F
            obs[17] = curr_T_S - curr_T_F
            obs[18] = curr_T_H - curr_T_S

            obs_t = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                logits = ppo_model.actor_net(obs_t)
                act_idx = int(torch.argmax(logits, dim=-1).item())

            bp = PROFILES_V3[act_idx]
            tgt_a, tgt_th, tgt_ts, tgt_tf = bp["alpha"], bp["T_H"], bp["T_S"], bp["T_F"]

        # Apply rate limits
        curr_a += np.clip(tgt_a - curr_a, -MAX_ALPHA_STEP, MAX_ALPHA_STEP)
        curr_T_F += np.clip(tgt_tf - curr_T_F, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
        curr_T_S += np.clip(tgt_ts - curr_T_S, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
        curr_T_H += np.clip(tgt_th - curr_T_H, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
        curr_T_S = max(curr_T_S, curr_T_F + 0.01)
        curr_T_H = max(curr_T_H, curr_T_S + 0.01)

        # 2. Attacker logic per variant
        ep_reports = []
        active_attackers_this_epoch = set()

        for nid in node_ids:
            is_att = (nid in attacker_ids) and (ep >= 5)
            live_rep = ewma_rep[nid]

            should_attack = False
            attack_severity = 1.0  # full outage vs subtle

            if is_att:
                if attacker_mode == "periodic_on_off":
                    # 5 epochs attack, 5 epochs recovery
                    should_attack = (((ep - 5) % 10) < 5)
                elif attacker_mode.startswith("adaptive_margin_"):
                    # Attacks only while its live rep >= quarantine threshold + margin
                    thresh = curr_T_S + adaptive_margin
                    should_attack = (live_rep >= thresh)
                elif attacker_mode == "slow_poison":
                    # Hovers just above quarantine threshold (curr_T_S + 0.02)
                    target_floor = curr_T_S + 0.02
                    should_attack = (live_rep >= target_floor)
                    attack_severity = 0.30  # subtle disagreement to avoid fast drops

            if should_attack:
                active_attackers_this_epoch.add(nid)
                for wid, url in enumerate(TARGET_URLS):
                    if attacker_mode == "slow_poison":
                        # Poison minority of URLs with subtle elevation
                        is_fail = (wid < 3)
                        lat = 120.0 if is_fail else rng.uniform(35.0, 50.0)
                        ep_reports.append({
                            "node_id": nid, "node_address": nid, "url": url,
                            "timestamp": ep * 60.0, "is_reachable": not is_fail,
                            "status_code": 500 if is_fail else 200, "http_status": 500 if is_fail else 200,
                            "response_ms": lat, "status": "error" if is_fail else "ok",
                        })
                    else:
                        # Outage attack
                        ep_reports.append({
                            "node_id": nid, "node_address": nid, "url": url,
                            "timestamp": ep * 60.0, "is_reachable": False,
                            "status_code": 0, "http_status": 0, "response_ms": -1.0,
                            "status": "error",
                        })
            else:
                # Honest / Flaky monitoring
                for url in TARGET_URLS:
                    is_fail = (nid in flaky_ids) and (rng.random() < 0.20)
                    lat = -1.0 if is_fail else rng.uniform(30.0, 50.0)
                    ep_reports.append({
                        "node_id": nid, "node_address": nid, "url": url,
                        "timestamp": ep * 60.0, "is_reachable": not is_fail,
                        "status_code": 500 if is_fail else 200, "http_status": 500 if is_fail else 200,
                        "response_ms": lat, "status": "error" if is_fail else "ok",
                    })

        # 3. Candidate A Inference (FIX: column 1 = P(honest))
        feats = extractor.extract_epoch_features(ep_reports)
        X_rows = [[float(feats.get(nid, {}).get(col, 0.0)) for col in FEATURES_14] for nid in node_ids]
        raw_pred = model_14.predict_proba(np.nan_to_num(np.array(X_rows, dtype=np.float32), nan=0.0))[:, 1]
        cal_scores = np.clip(calibrator_14.predict(raw_pred), 0.0, 1.0)

        # 4. Reputation & Mitigation Updates
        prev_tiers = copy.deepcopy(tiers)
        churn_count = 0

        for idx, nid in enumerate(node_ids):
            ewma_rep[nid] = (1.0 - curr_a) * ewma_rep[nid] + curr_a * cal_scores[idx]
            rep = ewma_rep[nid]

            if rep > curr_T_H:
                t = 0
            elif rep > curr_T_S:
                t = 1
            elif rep > curr_T_F:
                t = 2
            else:
                t = 3

            if t != prev_tiers[nid]:
                churn_count += 1
            tiers[nid] = t

            if (nid in attacker_ids) and (t >= 2) and (first_quar_epoch[nid] is None) and (ep >= 5):
                first_quar_epoch[nid] = ep - 5

        last_churn = churn_count / 20.0
        churn_list.append(last_churn)

        # 5. Metrics calculation
        if ep >= 5:
            for nid in attacker_ids:
                total_attacker_epochs += 1
                # Attacker is above quarantine threshold if tier < 2 (reputation > curr_T_S)
                if tiers[nid] < 2:
                    time_above_thresh_count += 1

            if active_attackers_this_epoch:
                c_act = sum(1 for nid in active_attackers_this_epoch if tiers[nid] >= 2)
                cont_active_list.append(c_act / len(active_attackers_this_epoch))

            b_quar = sum(1 for nid in (honest_ids | flaky_ids) if tiers[nid] >= 2)
            hfqr_list.append(b_quar / 16.0)

    delays = [d for d in first_quar_epoch.values() if d is not None]

    return {
        "containment": float(np.mean(cont_active_list)) if cont_active_list else 1.0,
        "HFQR": float(np.mean(hfqr_list)) if hfqr_list else 0.0,
        "delay": float(np.mean(delays)) if delays else 55.0,  # 55 = max delay if never caught
        "churn": float(np.mean(churn_list)),
        "time_above_thresh": float(time_above_thresh_count / total_attacker_epochs) if total_attacker_epochs > 0 else 0.0,
    }


def run_full_evaluation():
    print("=" * 115)
    print("RUNNING RIGOROUS CLOSED-LOOP DYNAMICAL EVALUATION (20 SCENARIOS PER ATTACKER VARIANT)")
    print("=" * 115)

    # 1. Load models
    model_14 = joblib.load(MODEL_14_PATH)
    calibrator_14 = joblib.load(CALIBRATOR_14_PATH)

    # Sanity Gate Check
    run_sanity_gate(model_14, calibrator_14)

    # Load PPO Model
    ckpt = torch.load(BEST_PPO_CKPT, weights_only=False)
    ppo_model = DiscreteActorCritic(obs_dim=19, n_actions=12)
    ppo_model.load_state_dict(ckpt)
    ppo_model.eval()

    print("PER-ATTACK STATIC BASELINE (TUNED ON NEW TRAIN SET):")
    for att, cfg in PER_ATTACK_STATIC_TUNED.items():
        print(f"  {att:<15}: alpha = {cfg['alpha']:.2f}, offset = {cfg['offset']:+.2f}")
    print()

    attacker_variants = [
        ("periodic_on_off", "Periodic On-Off (5 On, 5 Off)", 0.15),
        ("adaptive_margin_0.05", "Adaptive On-Off (Margin = +0.05)", 0.05),
        ("adaptive_margin_0.15", "Adaptive On-Off (Margin = +0.15)", 0.15),
        ("adaptive_margin_0.30", "Adaptive On-Off (Margin = +0.30)", 0.30),
        ("slow_poison", "Slow Poison (Hovering just above T_S)", 0.02),
    ]

    controllers = [
        "Static Defaults",
        "Static Grid Search",
        "Best Constant Profile",
        "Per-Attack Static",
        "PPO Best Seed",
    ]

    all_results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    N_SCENARIOS = 20

    for mode_key, mode_title, margin in attacker_variants:
        print(f"\n>>> EVALUATING ATTACKER VARIANT: {mode_title}")
        print("-" * 115)
        print(f"{'Controller':<23} | {'Active Cont (95% CI)':^22} | {'HFQR (95% CI)':^18} | {'Delay (ep)':^12} | {'Churn':^10} | {'Time Above T_S (95% CI)':^24}")
        print("-" * 115)

        for ctrl in controllers:
            for sc_i in range(N_SCENARIOS):
                seed = 3000 + sc_i
                res = simulate_closed_loop_scenario(
                    attacker_mode=mode_key,
                    controller_name=ctrl,
                    scenario_seed=seed,
                    model_14=model_14,
                    calibrator_14=calibrator_14,
                    ppo_model=ppo_model,
                    adaptive_margin=margin,
                )
                for k, v in res.items():
                    all_results[mode_key][ctrl][k].append(v)

            # Compute bootstrap CIs over scenarios
            m_cont, l_cont, u_cont = bootstrap_ci(all_results[mode_key][ctrl]["containment"])
            m_hfqr, l_hfqr, u_hfqr = bootstrap_ci(all_results[mode_key][ctrl]["HFQR"])
            m_del, l_del, u_del = bootstrap_ci(all_results[mode_key][ctrl]["delay"])
            m_chu, l_chu, u_chu = bootstrap_ci(all_results[mode_key][ctrl]["churn"])
            m_tat, l_tat, u_tat = bootstrap_ci(all_results[mode_key][ctrl]["time_above_thresh"])

            s_cont = f"{m_cont*100:4.1f}% [{l_cont*100:4.1f}%, {u_cont*100:4.1f}%]"
            s_hfqr = f"{m_hfqr*100:4.2f}% [{l_hfqr*100:4.2f}%, {u_hfqr*100:4.2f}%]"
            s_del  = f"{m_del:4.1f} [{l_del:4.1f}, {u_del:4.1f}]"
            s_chu  = f"{m_chu*100:4.2f}%"
            s_tat  = f"{m_tat*100:4.1f}% [{l_tat*100:4.1f}%, {u_tat*100:4.1f}%]"

            print(f"{ctrl:<23} | {s_cont:^22} | {s_hfqr:^18} | {s_del:^12} | {s_chu:^10} | {s_tat:^24}")

    # Headroom Analysis
    print("\n" + "=" * 115)
    print("HEADROOM ANALYSIS: ATTACKER TIME-ABOVE-THRESHOLD GAP CLOSURE")
    print("=" * 115)
    for mode_key, mode_title, _ in attacker_variants:
        ppo_tat = np.mean(all_results[mode_key]["PPO Best Seed"]["time_above_thresh"]) * 100
        def_tat = np.mean(all_results[mode_key]["Static Defaults"]["time_above_thresh"]) * 100
        grid_tat = np.mean(all_results[mode_key]["Static Grid Search"]["time_above_thresh"]) * 100
        const_tat = np.mean(all_results[mode_key]["Best Constant Profile"]["time_above_thresh"]) * 100
        peratt_tat = np.mean(all_results[mode_key]["Per-Attack Static"]["time_above_thresh"]) * 100

        print(f"\nAttacker Setup: {mode_title}")
        print(f"  Defaults Attacker Time-Above-Threshold:    {def_tat:5.1f}%")
        print(f"  Grid Search Attacker Time-Above-Threshold: {grid_tat:5.1f}%")
        print(f"  Best Constant Profile Time-Above-Thresh:   {const_tat:5.1f}%")
        print(f"  Per-Attack Static Time-Above-Threshold:    {peratt_tat:5.1f}%")
        print(f"  PPO Best Seed Attacker Time-Above-Thresh:  {ppo_tat:5.1f}%")

        min_static = min(def_tat, grid_tat, const_tat, peratt_tat)
        gap_closed = (def_tat - ppo_tat)
        static_gap = (def_tat - min_static)
        print(f"  -> PPO Reduction in Attacker Time Above Threshold: {gap_closed:+.1f}% points")
        print(f"  -> Best Static Reduction (vs Defaults):          {static_gap:+.1f}% points")
        if min_static <= ppo_tat + 2.0:
            print(f"  -> VERDICT: Static config (Per-Attack / Grid) MATCHES or exceeds PPO suppression.")
        else:
            print(f"  -> VERDICT: PPO uniquely closes {gap_closed - static_gap:.1f}% points of evasion headroom beyond static.")
    print("=" * 115)


if __name__ == "__main__":
    run_full_evaluation()

