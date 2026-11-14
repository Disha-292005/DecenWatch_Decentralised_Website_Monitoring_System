"""
rl/baselines.py

Benchmark baselines and policy evaluation for DecenWatch RL controller:
(a) Static Defaults: alpha=0.30, thresholds=(0.60, 0.38, 0.20).
(b) Static Grid Search: Best fixed (alpha, offset) chosen on TRAIN scenarios only,
    evaluated on held-out seeds and held-out attacks.
(c) PID Adaptive Controller: Dynamically adjusts alpha based on tier churn error,
    tuned on TRAIN scenarios only.
(d) Per-Scenario Oracle Static: Best static config per individual scenario (theoretical
    upper bound for any static policy).
"""

import os
import sys
import time
from typing import Dict, List, Tuple, Any, Callable, Optional
import numpy as np

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks import ScenarioSpec, TRAIN_ATTACKS, HELDOUT_ATTACKS
from rl.cache import load_cache, DEFAULT_CACHE_DIR
from rl.env import DecenWatchEnv, DEFAULT_ALPHA, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T

GRID_ALPHAS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
GRID_OFFSETS = [-0.10, -0.05, 0.0, 0.05, 0.10]


def evaluate_policy_on_scenario(
    policy_fn: Callable[[np.ndarray, Dict[str, Any], int], Any],
    scenario_data: Dict[str, Any],
) -> Dict[str, float]:
    """
    Executes a policy on a single cached scenario.
    Returns summary metrics across all epochs:
      containment, mean_detection_delay, HFQR, churn, total_reward.
    """
    env = DecenWatchEnv(scenario_data=scenario_data, discrete_mode=False)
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
        containments.append(info["containment"])
        hfqrs.append(info["HFQR"])
        churns.append(info["tier_churn"])
        if info.get("newly_contained_delays"):
            all_delays.extend(info["newly_contained_delays"])
        ep += 1

    mean_delay = float(np.mean(all_delays)) if all_delays else np.nan

    return {
        "containment": float(np.mean(containments)),
        "HFQR": float(np.mean(hfqrs)),
        "churn": float(np.mean(churns)),
        "mean_detection_delay": mean_delay,
        "total_reward": float(total_reward),
    }


def run_policy(
    policy_fn: Callable[[np.ndarray, Dict[str, Any], int], Any],
    scenarios: List[ScenarioSpec],
    cache_dir: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates policy over a set of scenarios and aggregates metrics per attack type.
    """
    per_attack_runs: Dict[str, List[Dict[str, float]]] = {}

    for spec in scenarios:
        data = load_cache(spec, cache_dir=cache_dir)
        metrics = evaluate_policy_on_scenario(policy_fn, data)
        per_attack_runs.setdefault(spec.attack_type, []).append(metrics)

    # Aggregate per attack type
    aggregated = {}
    all_rewards = []
    all_containments = []
    all_hfqrs = []
    all_churns = []
    all_delays = []

    for att, runs in per_attack_runs.items():
        cont = [r["containment"] for r in runs]
        hfqr = [r["HFQR"] for r in runs]
        chu = [r["churn"] for r in runs]
        rew = [r["total_reward"] for r in runs]
        delays = [r["mean_detection_delay"] for r in runs if not np.isnan(r["mean_detection_delay"])]

        aggregated[att] = {
            "containment": float(np.mean(cont)),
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

    # Network-wide overall average
    aggregated["OVERALL"] = {
        "containment": float(np.mean(all_containments)),
        "HFQR": float(np.mean(all_hfqrs)),
        "churn": float(np.mean(all_churns)),
        "mean_detection_delay": float(np.mean(all_delays)) if all_delays else np.nan,
        "total_reward": float(np.mean(all_rewards)),
    }

    return aggregated


# -------------------------------------------------------------------------
# Policy Definitions
# -------------------------------------------------------------------------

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
    If churn exceeds target (e.g. flapping or noisy environments), negative gain
    damps alpha toward 0.05 to smooth reputation oscillations and stabilize shards.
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

        # Standard default thresholds
        gap1 = DEFAULT_SUSPICIOUS_T - DEFAULT_FAULTY_T
        gap2 = DEFAULT_HEALTHY_T - DEFAULT_SUSPICIOUS_T
        return np.array([self.current_alpha, DEFAULT_FAULTY_T, gap1, gap2], dtype=np.float32)


def tune_static_grid_search(train_scenarios: List[ScenarioSpec], cache_dir: Optional[str] = None) -> Tuple[float, float, float]:
    """
    Searches (alpha x offset) grid on TRAIN scenarios only.
    Returns (best_alpha, best_offset, best_train_reward).
    """
    print(f"  Tuning static grid ({len(GRID_ALPHAS)} alphas x {len(GRID_OFFSETS)} offsets = {len(GRID_ALPHAS)*len(GRID_OFFSETS)} configs) on TRAIN...")
    best_config = (DEFAULT_ALPHA, 0.0)
    best_score = -np.inf

    for alpha in GRID_ALPHAS:
        for offset in GRID_OFFSETS:
            T_H = float(np.clip(DEFAULT_HEALTHY_T + offset, 0.50, 0.70))
            T_S = float(np.clip(DEFAULT_SUSPICIOUS_T + offset, 0.28, 0.48))
            T_F = float(np.clip(DEFAULT_FAULTY_T + offset, 0.10, 0.30))
            pol = make_static_policy(alpha, T_H, T_S, T_F)
            res = run_policy(pol, train_scenarios, cache_dir=cache_dir)
            score = res["OVERALL"]["total_reward"]
            if score > best_score:
                best_score = score
                best_config = (alpha, offset)

    print(f"  Best Grid Config on TRAIN: alpha={best_config[0]}, offset={best_config[1]:+.2f} (Reward={best_score:.2f})")
    return best_config[0], best_config[1], best_score


def tune_pid_gains(train_scenarios: List[ScenarioSpec], cache_dir: Optional[str] = None) -> PIDPolicy:
    """
    Tunes PID gains (Kp, Ki, Kd) on TRAIN scenarios only.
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
        res = run_policy(pid, train_scenarios, cache_dir=cache_dir)
        score = res["OVERALL"]["total_reward"]
        if score > best_score:
            best_score = score
            best_pid = PIDPolicy(Kp=Kp, Ki=Ki, Kd=Kd)

    print(f"  Best PID Gains on TRAIN: Kp={best_pid.Kp}, Ki={best_pid.Ki}, Kd={best_pid.Kd} (Reward={best_score:.2f})")
    return best_pid

    print(f"  Best PID Gains on TRAIN: Kp={best_pid.Kp}, Ki={best_pid.Ki}, Kd={best_pid.Kd} (Reward={best_score:.2f})")
    return best_pid


def evaluate_oracle_static(scenarios: List[ScenarioSpec], cache_dir: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """
    (d) Per-scenario oracle static config:
    Evaluates every grid config for each individual scenario and chooses the retrospective best.
    Provides the theoretical upper bound of static tuning.
    """
    per_attack_runs: Dict[str, List[Dict[str, float]]] = {}

    for spec in scenarios:
        data = load_cache(spec, cache_dir=cache_dir)
        best_scenario_metrics = None
        best_scenario_reward = -np.inf

        for alpha in GRID_ALPHAS:
            for offset in GRID_OFFSETS:
                T_H = np.clip(DEFAULT_HEALTHY_T + offset, 0.50, 0.70)
                T_S = np.clip(DEFAULT_SUSPICIOUS_T + offset, 0.28, 0.48)
                T_F = np.clip(DEFAULT_FAULTY_T + offset, 0.10, 0.30)
                pol = make_static_policy(alpha, T_H, T_S, T_F)
                m = evaluate_policy_on_scenario(pol, data)
                if m["total_reward"] > best_scenario_reward:
                    best_scenario_reward = m["total_reward"]
                    best_scenario_metrics = m

        per_attack_runs.setdefault(spec.attack_type, []).append(best_scenario_metrics)

    # Aggregate
    aggregated = {}
    all_rew = []
    all_cont = []
    all_hfqr = []
    all_churn = []
    all_delays = []

    for att, runs in per_attack_runs.items():
        cont = [r["containment"] for r in runs]
        hfqr = [r["HFQR"] for r in runs]
        chu = [r["churn"] for r in runs]
        rew = [r["total_reward"] for r in runs]
        delays = [r["mean_detection_delay"] for r in runs if not np.isnan(r["mean_detection_delay"])]

        aggregated[att] = {
            "containment": float(np.mean(cont)),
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
        "containment": float(np.mean(all_cont)),
        "HFQR": float(np.mean(all_hfqr)),
        "churn": float(np.mean(all_churn)),
        "mean_detection_delay": float(np.mean(all_delays)) if all_delays else np.nan,
        "total_reward": float(np.mean(all_rew)),
    }
    return aggregated


def run_baseline_comparison():
    from rl.analyze_signal import generate_specs_for_analysis

    print("=" * 90)
    print("DECENWATCH RL CONTROLLER BASELINE EVALUATION")
    print("=" * 90)

    # 1. Load scenario specifications matching cached runs
    specs = generate_specs_for_analysis(n_per_type=40, epochs=60, N=20)
    train_specs = [s for s in specs if s.attack_type in TRAIN_ATTACKS]
    heldout_specs = [s for s in specs if s.attack_type in HELDOUT_ATTACKS]

    print(f"Total scenarios loaded: {len(specs)} (TRAIN: {len(train_specs)}, HELDOUT: {len(heldout_specs)})")

    # 2. Baseline (a): Static Defaults
    print("\n[1/4] Evaluating Baseline (a): Static Defaults (alpha=0.30, 0.60/0.38/0.20)...")
    pol_defaults = make_static_policy(DEFAULT_ALPHA, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T)
    res_a_train = run_policy(pol_defaults, train_specs)
    res_a_heldout = run_policy(pol_defaults, heldout_specs)

    # 3. Baseline (b): Static Grid Search (TRAIN ONLY)
    print("\n[2/4] Tuning Baseline (b): Static Grid Search on TRAIN only...")
    best_alpha, best_offset, _ = tune_static_grid_search(train_specs)
    T_H_grid = float(np.clip(DEFAULT_HEALTHY_T + best_offset, 0.50, 0.70))
    T_S_grid = float(np.clip(DEFAULT_SUSPICIOUS_T + best_offset, 0.28, 0.48))
    T_F_grid = float(np.clip(DEFAULT_FAULTY_T + best_offset, 0.10, 0.30))
    pol_grid = make_static_policy(best_alpha, T_H_grid, T_S_grid, T_F_grid)
    res_b_train = run_policy(pol_grid, train_specs)
    res_b_heldout = run_policy(pol_grid, heldout_specs)

    # 4. Baseline (c): PID Dynamic Controller (TRAIN ONLY)
    print("\n[3/4] Tuning Baseline (c): PID Adaptive Controller on TRAIN only...")
    best_pid = tune_pid_gains(train_specs)
    res_c_train = run_policy(best_pid, train_specs)
    res_c_heldout = run_policy(best_pid, heldout_specs)

    # 5. Baseline (d): Per-Scenario Oracle Static Upper Bound
    print("\n[4/4] Evaluating Baseline (d): Per-Scenario Oracle Static Upper Bound...")
    res_d_train = evaluate_oracle_static(train_specs)
    res_d_heldout = evaluate_oracle_static(heldout_specs)

    # 6. Display Comparison Tables
    all_attacks = TRAIN_ATTACKS + HELDOUT_ATTACKS

    print("\n" + "=" * 105)
    print(f"{'Attack Type':<14} | {'Policy':<22} | {'Containment':<12} | {'HFQR':<10} | {'Churn':<10} | {'Mean Delay':<10} | {'Reward':<10}")
    print("-" * 105)

    policies = [
        ("Defaults", res_a_train, res_a_heldout),
        (f"Grid (a={best_alpha},off={best_offset:+.2f})", res_b_train, res_b_heldout),
        ("PID Dynamic", res_c_train, res_c_heldout),
        ("Oracle Static", res_d_train, res_d_heldout),
    ]

    for att in all_attacks:
        set_name = "TRAIN" if att in TRAIN_ATTACKS else "HELDOUT"
        for pol_name, tr_dict, ho_dict in policies:
            target_dict = tr_dict if att in TRAIN_ATTACKS else ho_dict
            m = target_dict.get(att, {})
            cont = f"{m.get('containment', 0.0) * 100:.1f}%"
            hfqr = f"{m.get('HFQR', 0.0) * 100:.2f}%"
            chu = f"{m.get('churn', 0.0):.4f}"
            del_val = m.get("mean_detection_delay", np.nan)
            delay = f"{del_val:.1f}" if not np.isnan(del_val) else "N/A"
            rew = f"{m.get('total_reward', 0.0):.2f}"
            print(f"{att:<14} | {pol_name:<22} | {cont:<12} | {hfqr:<10} | {chu:<10} | {delay:<10} | {rew:<10}")
        print("-" * 105)

    print("\n" + "=" * 105)
    print("SUMMARY COMPARISON")
    print("=" * 105)
    print(f"{'Dataset':<10} | {'Policy':<24} | {'Containment':<12} | {'HFQR':<10} | {'Churn':<10} | {'Reward':<10}")
    print("-" * 105)

    for pol_name, tr_dict, ho_dict in policies:
        tr_m = tr_dict["OVERALL"]
        print(f"{'TRAIN':<10} | {pol_name:<24} | {tr_m['containment']*100:.1f}%{'':<6} | {tr_m['HFQR']*100:.2f}%{'':<4} | {tr_m['churn']:.4f}{'':<4} | {tr_m['total_reward']:.2f}")

    print("-" * 105)
    for pol_name, tr_dict, ho_dict in policies:
        ho_m = ho_dict["OVERALL"]
        print(f"{'HELDOUT':<10} | {pol_name:<24} | {ho_m['containment']*100:.1f}%{'':<6} | {ho_m['HFQR']*100:.2f}%{'':<4} | {ho_m['churn']:.4f}{'':<4} | {ho_m['total_reward']:.2f}")

    print("-" * 105)
    train_gap = res_d_train["OVERALL"]["total_reward"] - res_b_train["OVERALL"]["total_reward"]
    heldout_gap = res_d_heldout["OVERALL"]["total_reward"] - res_b_heldout["OVERALL"]["total_reward"]
    print(f"\nSTATIC TUNING HEADROOM GAP: Oracle Static (d) minus Static Grid Search (b):")
    print(f"  TRAIN Scenarios Headroom Gap:   +{train_gap:.2f} reward points")
    print(f"  HELDOUT Scenarios Headroom Gap: +{heldout_gap:.2f} reward points")
    print("=" * 105)


if __name__ == "__main__":
    run_baseline_comparison()

