"""
rl/baselines_v2.py

Benchmark baselines, static grid search, PID adaptive control, and per-scenario oracle static
evaluation for DecenWatch RL controller (v2) on Candidate A scenario caches.

Baselines Evaluated:
(a) Static Defaults: alpha=0.30, thresholds=(0.60, 0.38, 0.20).
(b) Static Grid Search: Best fixed (alpha, offset) chosen on TRAIN scenarios only,
    evaluated on held-out attacks and seeds.
(c) PID Adaptive Controller: Dynamically adjusts alpha based on tier churn error,
    tuned on TRAIN scenarios only.
(d) Per-Scenario Oracle Static: Best static config per individual scenario (theoretical
    upper bound for any static policy).

Analyses Produced:
1. Per-attack performance tables for TRAIN and HELDOUT (containment, HFQR, delay, churn, reward).
2. Gap(oracle - grid) with 1,000 bootstrap confidence intervals over scenarios.
3. Distribution of best alpha and threshold offset across scenarios, grouped by attack archetype.
4. G2 audit: Analysis of honest and flaky false quarantines under default parameters.
"""

import os
import sys
import time
from typing import Dict, List, Tuple, Any, Callable, Optional
import numpy as np
import pandas as pd

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks_v2 import ScenarioSpec, TRAIN_ATTACKS, HELDOUT_ATTACKS
from rl.cache_v2 import generate_specs_v2, load_cache_v2, DEFAULT_CACHE_V2_DIR
from rl.env_v2 import (
    DecenWatchEnvV2,
    DEFAULT_ALPHA,
    DEFAULT_HEALTHY_T,
    DEFAULT_SUSPICIOUS_T,
    DEFAULT_FAULTY_T,
    CLAMP_T_F_MIN,
    CLAMP_T_F_MAX,
    CLAMP_T_S_MIN,
    CLAMP_T_S_MAX,
    CLAMP_T_H_MIN,
    CLAMP_T_H_MAX,
)

GRID_ALPHAS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
GRID_OFFSETS = [-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20]


def evaluate_policy_on_scenario(
    policy_fn: Callable[[np.ndarray, Dict[str, Any], int], Any],
    scenario_data: Dict[str, Any],
) -> Dict[str, float]:
    """
    Executes a policy on a single cached scenario.
    Returns summary metrics across all epochs:
      containment, mean_detection_delay, HFQR, churn, total_reward.
    """
    env = DecenWatchEnvV2(scenario_data=scenario_data, discrete_mode=False)
    obs, info = env.reset()

    total_reward = 0.0
    containments = []
    hfqrs = []
    churns = []
    all_delays = []

    terminated = False
    ep = 0
    while not terminated:
        action = policy_fn(obs, info, ep)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if not np.isnan(info["containment"]):
            containments.append(info["containment"])
        hfqrs.append(info["HFQR"])
        churns.append(info["tier_churn"])
        if info.get("newly_contained_delays"):
            all_delays.extend(info["newly_contained_delays"])
        ep += 1

    mean_delay = float(np.mean(all_delays)) if all_delays else np.nan
    mean_cont = float(np.mean(containments)) if containments else np.nan

    return {
        "containment": mean_cont,
        "HFQR": float(np.mean(hfqrs)),
        "churn": float(np.mean(churns)),
        "mean_detection_delay": mean_delay,
        "total_reward": float(total_reward),
        "max_hfqr": float(np.max(hfqrs)) if hfqrs else 0.0,
        "any_quarantine_honest": bool(np.any(np.array(hfqrs) > 0)),
    }


def make_static_policy(alpha: float, T_H: float, T_S: float, T_F: float):
    """Generates a static action function returning [alpha, T_F, gap1, gap2]."""
    gap1 = T_S - T_F
    gap2 = T_H - T_S
    action = np.array([alpha, T_F, gap1, gap2], dtype=np.float32)

    def policy(obs, info, ep):
        return action

    return policy


class PIDPolicy:
    """
    PID Controller for dynamic alpha adaptation driven by tier churn.
    Error signal: e_t = tier_churn_t - target_churn (target = 0.05).
    """
    def __init__(
        self,
        Kp: float = -0.5,
        Ki: float = -0.05,
        Kd: float = -0.1,
        target_churn: float = 0.05,
        base_alpha: float = 0.30,
    ):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.target_churn = target_churn
        self.base_alpha = base_alpha
        self.integral = 0.0
        self.prev_error = 0.0
        self.current_alpha = base_alpha

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.current_alpha = self.base_alpha

    def __call__(self, obs: np.ndarray, info: Dict[str, Any], ep: int) -> np.ndarray:
        if ep == 0:
            self.reset()
            churn = 0.0
        else:
            churn = float(info.get("tier_churn", 0.0))

        error = churn - self.target_churn
        self.integral = float(np.clip(self.integral + error, -2.0, 2.0))
        derivative = error - self.prev_error
        self.prev_error = error

        delta_alpha = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        self.current_alpha = float(np.clip(self.current_alpha + delta_alpha, 0.05, 0.50))

        gap1 = DEFAULT_SUSPICIOUS_T - DEFAULT_FAULTY_T
        gap2 = DEFAULT_HEALTHY_T - DEFAULT_SUSPICIOUS_T
        return np.array([self.current_alpha, DEFAULT_FAULTY_T, gap1, gap2], dtype=np.float32)


def run_policy_on_scenarios(
    policy_fn: Callable[[np.ndarray, Dict[str, Any], int], Any],
    specs: List[ScenarioSpec],
    loaded_data: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, Any]]]:
    """
    Evaluates policy over a set of pre-loaded scenario data.
    Returns (aggregated_dict, per_scenario_metrics_list).
    """
    per_attack_runs: Dict[str, List[Dict[str, float]]] = {}
    detailed_runs = []

    for spec in specs:
        h = spec.get_scenario_hash()
        data = loaded_data[h]
        metrics = evaluate_policy_on_scenario(policy_fn, data)
        per_attack_runs.setdefault(spec.attack_type, []).append(metrics)
        detailed_entry = dict(metrics)
        detailed_entry["attack_type"] = spec.attack_type
        detailed_entry["seed"] = spec.seed
        detailed_entry["scenario_hash"] = h
        detailed_runs.append(detailed_entry)

    aggregated = {}
    all_rewards = []
    all_containments = []
    all_hfqrs = []
    all_churns = []
    all_delays = []

    for att, runs in per_attack_runs.items():
        cont = [r["containment"] for r in runs if not np.isnan(r["containment"])]
        hfqr = [r["HFQR"] for r in runs]
        chu = [r["churn"] for r in runs]
        rew = [r["total_reward"] for r in runs]
        delays = [r["mean_detection_delay"] for r in runs if not np.isnan(r["mean_detection_delay"])]

        aggregated[att] = {
            "containment": float(np.mean(cont)) if cont else np.nan,
            "HFQR": float(np.mean(hfqr)),
            "churn": float(np.mean(chu)),
            "mean_detection_delay": float(np.mean(delays)) if delays else np.nan,
            "total_reward": float(np.mean(rew)),
        }

        all_containments.extend(cont)
        all_hfqrs.extend(hfqr)
        all_churns.extend(chu)
        all_rewards.extend(rew)
        all_delays.extend(delays)

    aggregated["OVERALL"] = {
        "containment": float(np.mean(all_containments)) if all_containments else np.nan,
        "HFQR": float(np.mean(all_hfqrs)),
        "churn": float(np.mean(all_churns)),
        "mean_detection_delay": float(np.mean(all_delays)) if all_delays else np.nan,
        "total_reward": float(np.mean(all_rewards)),
    }

    return aggregated, detailed_runs


def tune_static_grid_search(
    train_specs: List[ScenarioSpec],
    loaded_data: Dict[str, Dict[str, Any]],
) -> Tuple[float, float, float]:
    """
    Searches (alpha x offset) grid on TRAIN scenarios only.
    Returns (best_alpha, best_offset, best_train_reward).
    """
    print(f"  Tuning static grid ({len(GRID_ALPHAS)} alphas x {len(GRID_OFFSETS)} offsets = {len(GRID_ALPHAS)*len(GRID_OFFSETS)} configs) on TRAIN...")
    best_config = (DEFAULT_ALPHA, 0.0)
    best_score = -np.inf

    for alpha in GRID_ALPHAS:
        for offset in GRID_OFFSETS:
            T_H = float(np.clip(DEFAULT_HEALTHY_T + offset, CLAMP_T_H_MIN, CLAMP_T_H_MAX))
            T_S = float(np.clip(DEFAULT_SUSPICIOUS_T + offset, CLAMP_T_S_MIN, CLAMP_T_S_MAX))
            T_F = float(np.clip(DEFAULT_FAULTY_T + offset, CLAMP_T_F_MIN, CLAMP_T_F_MAX))
            pol = make_static_policy(alpha, T_H, T_S, T_F)
            res, _ = run_policy_on_scenarios(pol, train_specs, loaded_data)
            score = res["OVERALL"]["total_reward"]
            if score > best_score:
                best_score = score
                best_config = (alpha, offset)

    print(f"  Best Grid Config on TRAIN: alpha={best_config[0]}, offset={best_config[1]:+.2f} (Reward={best_score:.2f})")
    return best_config[0], best_config[1], best_score


def tune_pid_gains(
    train_specs: List[ScenarioSpec],
    loaded_data: Dict[str, Dict[str, Any]],
) -> PIDPolicy:
    """
    Tunes PID controller gains on TRAIN scenarios only.
    """
    print("  Tuning PID controller gains on TRAIN...")
    candidate_gains = [
        (-1.0, -0.10, -0.20),
        (-0.5, -0.05, -0.10),
        (-0.2, -0.02, -0.05),
        (0.0, 0.0, 0.0),
        (0.2, 0.02, 0.05),
        (0.5, 0.05, 0.10),
    ]

    best_pid = PIDPolicy(Kp=-0.5, Ki=-0.05, Kd=-0.10)
    best_score = -np.inf

    for Kp, Ki, Kd in candidate_gains:
        pid = PIDPolicy(Kp=Kp, Ki=Ki, Kd=Kd)
        res, _ = run_policy_on_scenarios(pid, train_specs, loaded_data)
        score = res["OVERALL"]["total_reward"]
        if score > best_score:
            best_score = score
            best_pid = PIDPolicy(Kp=Kp, Ki=Ki, Kd=Kd)

    print(f"  Best PID Gains on TRAIN: Kp={best_pid.Kp}, Ki={best_pid.Ki}, Kd={best_pid.Kd} (Reward={best_score:.2f})")
    return best_pid


def evaluate_oracle_static_all(
    specs: List[ScenarioSpec],
    loaded_data: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, Any]]]:
    """
    (d) Per-scenario oracle static config:
    Evaluates every grid config for each individual scenario and chooses the retrospective best.
    Provides the theoretical upper bound of static tuning.
    """
    per_attack_runs: Dict[str, List[Dict[str, float]]] = {}
    detailed_oracle_runs = []

    for spec in specs:
        h = spec.get_scenario_hash()
        data = loaded_data[h]

        best_m = None
        best_rew = -np.inf
        best_alpha = DEFAULT_ALPHA
        best_offset = 0.0

        for alpha in GRID_ALPHAS:
            for offset in GRID_OFFSETS:
                T_H = float(np.clip(DEFAULT_HEALTHY_T + offset, CLAMP_T_H_MIN, CLAMP_T_H_MAX))
                T_S = float(np.clip(DEFAULT_SUSPICIOUS_T + offset, CLAMP_T_S_MIN, CLAMP_T_S_MAX))
                T_F = float(np.clip(DEFAULT_FAULTY_T + offset, CLAMP_T_F_MIN, CLAMP_T_F_MAX))
                pol = make_static_policy(alpha, T_H, T_S, T_F)
                m = evaluate_policy_on_scenario(pol, data)
                if m["total_reward"] > best_rew:
                    best_rew = m["total_reward"]
                    best_m = m
                    best_alpha = alpha
                    best_offset = offset

        entry = dict(best_m)
        entry["attack_type"] = spec.attack_type
        entry["seed"] = spec.seed
        entry["best_alpha"] = best_alpha
        entry["best_offset"] = best_offset
        detailed_oracle_runs.append(entry)
        per_attack_runs.setdefault(spec.attack_type, []).append(best_m)

    # Aggregates
    aggregated = {}
    all_rew = []
    all_cont = []
    all_hfqr = []
    all_churn = []
    all_delays = []

    for att, runs in per_attack_runs.items():
        cont = [r["containment"] for r in runs if not np.isnan(r["containment"])]
        hfqr = [r["HFQR"] for r in runs]
        chu = [r["churn"] for r in runs]
        rew = [r["total_reward"] for r in runs]
        delays = [r["mean_detection_delay"] for r in runs if not np.isnan(r["mean_detection_delay"])]

        aggregated[att] = {
            "containment": float(np.mean(cont)) if cont else np.nan,
            "HFQR": float(np.mean(hfqr)),
            "churn": float(np.mean(chu)),
            "mean_detection_delay": float(np.mean(delays)) if delays else np.nan,
            "total_reward": float(np.mean(rew)),
        }
        all_cont.extend(cont)
        all_hfqr.extend(hfqr)
        all_churn.extend(chu)
        all_rew.extend(rew)
        all_delays.extend(delays)

    aggregated["OVERALL"] = {
        "containment": float(np.mean(all_cont)) if all_cont else np.nan,
        "HFQR": float(np.mean(all_hfqr)),
        "churn": float(np.mean(all_churn)),
        "mean_detection_delay": float(np.mean(all_delays)) if all_delays else np.nan,
        "total_reward": float(np.mean(all_rew)),
    }

    return aggregated, detailed_oracle_runs


def compute_bootstrap_ci(
    values: np.ndarray,
    n_bootstraps: int = 1000,
    rng_seed: int = 42,
) -> Tuple[float, float, float]:
    """Computes mean and 95% bootstrap confidence interval."""
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(rng_seed)
    mean_val = float(np.mean(values))
    boot_means = np.empty(n_bootstraps, dtype=np.float64)
    n = len(values)
    for b in range(n_bootstraps):
        sample = rng.choice(values, size=n, replace=True)
        boot_means[b] = np.mean(sample)
    ci_lower = float(np.percentile(boot_means, 2.5))
    ci_upper = float(np.percentile(boot_means, 97.5))
    return mean_val, ci_lower, ci_upper


def run_baseline_evaluation_v2():
    t0 = time.perf_counter()
    print("=" * 105)
    print("DECENWATCH RL CONTROLLER BASELINE EVALUATION (v2)")
    print("=" * 105)

    # 1. Load scenario specs
    specs = generate_specs_v2(n_per_type=40, epochs=60, N=20)
    train_specs = [s for s in specs if s.attack_type in TRAIN_ATTACKS]
    heldout_specs = [s for s in specs if s.attack_type in HELDOUT_ATTACKS]

    print(f"Loaded {len(specs)} scenario specifications (TRAIN: {len(train_specs)}, HELDOUT: {len(heldout_specs)})")

    # 2. Pre-load all scenario data into memory for ultra-fast evaluation
    print("Loading cached scenarios into memory...")
    t_load = time.perf_counter()
    loaded_data = {}
    for s in specs:
        h = s.get_scenario_hash()
        loaded_data[h] = load_cache_v2(s)
    print(f"Pre-loaded {len(loaded_data)} scenarios in {time.perf_counter() - t_load:.2f} s.")

    # 3. Baseline (a): Static Defaults (alpha=0.30, 0.60/0.38/0.20)
    print("\n[1/4] Evaluating Baseline (a): Static Defaults...")
    pol_defaults = make_static_policy(DEFAULT_ALPHA, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T)
    res_a_train, runs_a_train = run_policy_on_scenarios(pol_defaults, train_specs, loaded_data)
    res_a_heldout, runs_a_heldout = run_policy_on_scenarios(pol_defaults, heldout_specs, loaded_data)

    # 4. Baseline (b): Static Grid Search (TRAIN ONLY)
    print("\n[2/4] Tuning Baseline (b): Static Grid Search on TRAIN only...")
    best_alpha, best_offset, _ = tune_static_grid_search(train_specs, loaded_data)
    T_H_grid = float(np.clip(DEFAULT_HEALTHY_T + best_offset, CLAMP_T_H_MIN, CLAMP_T_H_MAX))
    T_S_grid = float(np.clip(DEFAULT_SUSPICIOUS_T + best_offset, CLAMP_T_S_MIN, CLAMP_T_S_MAX))
    T_F_grid = float(np.clip(DEFAULT_FAULTY_T + best_offset, CLAMP_T_F_MIN, CLAMP_T_F_MAX))
    pol_grid = make_static_policy(best_alpha, T_H_grid, T_S_grid, T_F_grid)
    res_b_train, runs_b_train = run_policy_on_scenarios(pol_grid, train_specs, loaded_data)
    res_b_heldout, runs_b_heldout = run_policy_on_scenarios(pol_grid, heldout_specs, loaded_data)

    # 5. Baseline (c): PID Dynamic Controller (TRAIN ONLY)
    print("\n[3/4] Tuning Baseline (c): PID Adaptive Controller on TRAIN only...")
    best_pid = tune_pid_gains(train_specs, loaded_data)
    res_c_train, runs_c_train = run_policy_on_scenarios(best_pid, train_specs, loaded_data)
    res_c_heldout, runs_c_heldout = run_policy_on_scenarios(best_pid, heldout_specs, loaded_data)

    # 6. Baseline (d): Per-Scenario Oracle Static Upper Bound
    print("\n[4/4] Evaluating Baseline (d): Per-Scenario Oracle Static Upper Bound...")
    res_d_train, oracle_runs_train = evaluate_oracle_static_all(train_specs, loaded_data)
    res_d_heldout, oracle_runs_heldout = evaluate_oracle_static_all(heldout_specs, loaded_data)

    # 7. Print Performance Comparison Tables
    all_attacks = TRAIN_ATTACKS + HELDOUT_ATTACKS
    policies = [
        ("Defaults", res_a_train, res_a_heldout),
        (f"Grid (a={best_alpha},off={best_offset:+.2f})", res_b_train, res_b_heldout),
        (f"PID (Kp={best_pid.Kp})", res_c_train, res_c_heldout),
        ("Oracle Static", res_d_train, res_d_heldout),
    ]

    print("\n" + "=" * 115)
    print("DETAILED PERFORMANCE BY ATTACK TYPE AND POLICY")
    print("=" * 115)
    print(f"{'Attack Type':<14} | {'Policy':<25} | {'Containment':<12} | {'HFQR':<10} | {'Churn':<10} | {'Mean Delay':<10} | {'Reward':<10}")
    print("-" * 115)

    for att in all_attacks:
        for pol_name, tr_dict, ho_dict in policies:
            target_dict = tr_dict if att in TRAIN_ATTACKS else ho_dict
            m = target_dict.get(att, {})
            cont_val = m.get('containment', np.nan)
            cont = f"{cont_val * 100:.1f}%" if not np.isnan(cont_val) else "N/A (benign)"
            hfqr = f"{m.get('HFQR', 0.0) * 100:.2f}%"
            chu = f"{m.get('churn', 0.0):.4f}"
            del_val = m.get("mean_detection_delay", np.nan)
            delay = f"{del_val:.1f}" if not np.isnan(del_val) else "N/A"
            rew = f"{m.get('total_reward', 0.0):.2f}"
            print(f"{att:<14} | {pol_name:<25} | {cont:<12} | {hfqr:<10} | {chu:<10} | {delay:<10} | {rew:<10}")
        print("-" * 115)

    print("\n" + "=" * 115)
    print("SUMMARY COMPARISON ACROSS SPLITS")
    print("=" * 115)
    print(f"{'Dataset':<10} | {'Policy':<26} | {'Containment':<14} | {'HFQR':<10} | {'Churn':<10} | {'Reward':<10}")
    print("-" * 115)

    for pol_name, tr_dict, ho_dict in policies:
        tr_m = tr_dict["OVERALL"]
        cont_str = f"{tr_m['containment']*100:.1f}%" if not np.isnan(tr_m['containment']) else "N/A"
        print(f"{'TRAIN':<10} | {pol_name:<26} | {cont_str:<14} | {tr_m['HFQR']*100:.2f}%{'':<4} | {tr_m['churn']:.4f}{'':<4} | {tr_m['total_reward']:.2f}")

    print("-" * 115)
    for pol_name, tr_dict, ho_dict in policies:
        ho_m = ho_dict["OVERALL"]
        cont_str = f"{ho_m['containment']*100:.1f}%" if not np.isnan(ho_m['containment']) else "N/A"
        print(f"{'HELDOUT':<10} | {pol_name:<26} | {cont_str:<14} | {ho_m['HFQR']*100:.2f}%{'':<4} | {ho_m['churn']:.4f}{'':<4} | {ho_m['total_reward']:.2f}")
    print("=" * 115)

    # 8. Compute gap(oracle - grid) with Bootstrap Confidence Intervals
    gaps_train = np.array([o["total_reward"] - g["total_reward"] for o, g in zip(oracle_runs_train, runs_b_train)])
    gaps_heldout = np.array([o["total_reward"] - g["total_reward"] for o, g in zip(oracle_runs_heldout, runs_b_heldout)])
    gaps_all = np.concatenate([gaps_train, gaps_heldout])

    mean_tr, ci_l_tr, ci_u_tr = compute_bootstrap_ci(gaps_train)
    mean_ho, ci_l_ho, ci_u_ho = compute_bootstrap_ci(gaps_heldout)
    mean_all, ci_l_all, ci_u_all = compute_bootstrap_ci(gaps_all)

    print("\n" + "=" * 105)
    print("GAP(ORACLE - GRID) HEADROOM ANALYSIS (1,000 Bootstrap Resamples)")
    print("=" * 105)
    print(f"TRAIN Scenarios (N=200):   +{mean_tr:.2f} reward points  [95% CI: {ci_l_tr:+.2f}, {ci_u_tr:+.2f}]")
    print(f"HELDOUT Scenarios (N=80):  +{mean_ho:.2f} reward points  [95% CI: {ci_l_ho:+.2f}, {ci_u_ho:+.2f}]")
    print(f"OVERALL Scenarios (N=280): +{mean_all:.2f} reward points  [95% CI: {ci_l_all:+.2f}, {ci_u_all:+.2f}]")
    print("=" * 105)

    # 9. Distribution of Best Alpha and Threshold Offset across Scenarios Grouped by Attack Archetype
    oracle_all = oracle_runs_train + oracle_runs_heldout
    df_oracle = pd.DataFrame(oracle_all)

    print("\n" + "=" * 105)
    print("DISTRIBUTION OF ORACLE BEST (ALPHA, THRESHOLD OFFSET) BY ATTACK ARCHETYPE")
    print("=" * 105)
    print(f"{'Attack Archetype':<16} | {'Count':<6} | {'Mean Alpha':<11} | {'Alpha Mode':<11} | {'Mean Offset':<12} | {'Offset Mode':<12}")
    print("-" * 105)

    for att in all_attacks:
        sub = df_oracle[df_oracle["attack_type"] == att]
        cnt = len(sub)
        m_a = sub["best_alpha"].mean()
        mode_a = sub["best_alpha"].mode()[0]
        m_off = sub["best_offset"].mean()
        mode_off = sub["best_offset"].mode()[0]
        off_str = f"{m_off:+.2f}"
        mode_off_str = f"{mode_off:+.2f}"
        print(f"{att:<16} | {cnt:<6} | {m_a:<11.2f} | {mode_a:<11.2f} | {off_str:<12} | {mode_off_str:<12}")
    print("=" * 105)

    # 10. Research Gap G2 Audit (False Quarantine of Honest and Flaky Nodes under Defaults)
    df_defaults = pd.DataFrame(runs_a_train + runs_a_heldout)
    print("\n" + "=" * 105)
    print("RESEARCH GAP G2 AUDIT: FALSE QUARANTINES UNDER STATIC DEFAULTS")
    print("=" * 105)
    print(f"{'Attack Archetype':<16} | {'Total Scenarios':<16} | {'Scenarios w/ HFQR > 0':<22} | {'Mean HFQR (%)':<15} | {'Max HFQR (%)':<15}")
    print("-" * 105)

    for att in all_attacks:
        sub = df_defaults[df_defaults["attack_type"] == att]
        cnt = len(sub)
        n_quar = int((sub["max_hfqr"] > 0).sum())
        mean_hf = sub["HFQR"].mean() * 100
        max_hf = sub["max_hfqr"].max() * 100
        print(f"{att:<16} | {cnt:<16} | {n_quar:<22} | {mean_hf:<15.2f}% | {max_hf:<15.2f}%")
    print("=" * 105)

    total_quar_scenarios = int((df_defaults["max_hfqr"] > 0).sum())
    flaky_quar_scenarios = int((df_defaults[df_defaults["attack_type"] == "flaky"]["max_hfqr"] > 0).sum())
    honest_quar_scenarios = int((df_defaults[df_defaults["attack_type"] == "honest_only"]["max_hfqr"] > 0).sum())

    print(f"\nG2 Visibility Summary:")
    print(f"  * Total Scenarios with Honest/Flaky Quarantines under Defaults: {total_quar_scenarios} / {len(df_defaults)} ({total_quar_scenarios/len(df_defaults)*100:.1f}%)")
    print(f"  * Flaky-Only Scenarios with False Quarantines: {flaky_quar_scenarios} / 40 ({flaky_quar_scenarios/40*100:.1f}%)")
    print(f"  * Honest-Only Scenarios with False Quarantines: {honest_quar_scenarios} / 40 ({honest_quar_scenarios/40*100:.1f}%)")
    print(f"  * G2 Visibility Verdict: {'CONFIRMED VISIBLE' if total_quar_scenarios > 0 else 'NOT VISIBLE'}")
    print("=" * 105)

    # 11. Final One-Line Verdict
    gap_positive = (ci_l_all > 0.0)
    verdict = "CONFIRMED: The headroom gap(oracle - grid) is strictly positive with a 95% bootstrap confidence interval strictly above zero." if gap_positive else "INCONCLUSIVE: The headroom gap CI spans or falls below zero."
    print(f"\nFINAL VERDICT: {verdict}")
    print("=" * 105)

    return {
        "gap_all": (mean_all, ci_l_all, ci_u_all),
        "gap_train": (mean_tr, ci_l_tr, ci_u_tr),
        "gap_heldout": (mean_ho, ci_l_ho, ci_u_ho),
        "df_oracle": df_oracle,
        "df_defaults": df_defaults,
    }


if __name__ == "__main__":
    run_baseline_evaluation_v2()

