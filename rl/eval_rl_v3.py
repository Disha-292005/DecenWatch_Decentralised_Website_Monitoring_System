"""
rl/eval_rl_v3.py

Comprehensive evaluation suite for existing RL checkpoints (v2) and static baselines.
Evaluates:
- All 5 seeds x {discrete_hfqr2, discrete_hfqr20, continuous_hfqr2} on HELDOUT and TRAIN-val.
- Reports per-seed rows and mean +- 95% CI across seeds, per attack type, for reward, containment, HFQR, churn, delay.
- Per-seed gap closure (policy - grid) / (oracle - grid) on HELDOUT and mean across seeds.
- Table of ALL 10 constant profiles on HELDOUT and TRAIN-val.
- Per-seed profile usage by attack type and mean number of profile switches per 60-epoch episode.
- Report how many seeds collapse to a single profile (>90% one profile on every attack type).
- Paired bootstrap over scenarios: PPO seed-mean vs grid, vs best constant profile (chosen on TRAIN-val only), vs defaults.
"""

import os
import sys
import time
import json
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Callable, Optional
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

from rl.attacks_v2 import ScenarioSpec, TRAIN_ATTACKS, HELDOUT_ATTACKS
from rl.cache_v2 import generate_specs_v2, load_cache_v2, DEFAULT_CACHE_V2_DIR
from rl.profiles import PROFILES, PROFILE_ACTION_VECTORS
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
    MAX_ALPHA_STEP,
    MAX_THRESHOLD_STEP,
)
from rl.train_rl import DiscreteActorCritic, ContinuousActorCritic
from rl.baselines_v2 import PIDPolicy

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "artifacts"))

GRID_ALPHAS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
GRID_OFFSETS = [-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20]

PER_ATTACK_STATIC_MAP = {
    "honest_only":  {"alpha": 0.30, "offset":  0.00},
    "flaky":        {"alpha": 0.30, "offset":  0.00},
    "blatant":      {"alpha": 0.50, "offset": +0.15},
    "subtle_drift": {"alpha": 0.30, "offset":  0.00},
    "flapping":     {"alpha": 0.50, "offset": +0.15},
    "collusion":    {"alpha": 0.50, "offset": +0.15},
    "onoff":        {"alpha": 0.50, "offset": +0.15},
}


def make_static_policy(alpha: float, T_H: float, T_S: float, T_F: float):
    gap1 = T_S - T_F
    gap2 = T_H - T_S
    action = np.array([alpha, T_F, gap1, gap2], dtype=np.float32)
    def policy(obs, info, ep):
        return action
    return policy


def evaluate_policy_detailed(
    policy_fn: Callable[[np.ndarray, Dict[str, Any], int], Any],
    scenario_data: Dict[str, Any],
) -> Dict[str, Any]:
    env = DecenWatchEnvV2(scenario_data=scenario_data, discrete_mode=False)
    obs, info = env.reset()

    containments = []
    hfqrs = []
    churns = []
    action_diff_sqs = []
    all_delays = []
    profile_indices = []
    actions_taken = []

    terminated = False
    ep = 0
    while not terminated:
        action = policy_fn(obs, info, ep)
        actions_taken.append(action)

        if isinstance(action, (int, np.integer)):
            prof_idx = int(action)
            action_vec = PROFILE_ACTION_VECTORS[prof_idx]
        else:
            action_vec = np.asarray(action, dtype=np.float32).flatten()
            dists = [np.sum((action_vec - pv) ** 2) for pv in PROFILE_ACTION_VECTORS]
            prof_idx = int(np.argmin(dists))

        profile_indices.append(prof_idx)

        if ep == 0:
            diff_sq = 0.0
        else:
            prev_act = actions_taken[-2]
            if isinstance(prev_act, (int, np.integer)):
                prev_vec = PROFILE_ACTION_VECTORS[int(prev_act)]
            else:
                prev_vec = np.asarray(prev_act, dtype=np.float32).flatten()
            diff_sq = float(np.sum((action_vec - prev_vec) ** 2))
        action_diff_sqs.append(diff_sq)

        obs, reward, terminated, truncated, info = env.step(action_vec)
        if not np.isnan(info["containment"]):
            containments.append(info["containment"])
        hfqrs.append(info["HFQR"])
        churns.append(info["tier_churn"])
        if info.get("newly_contained_delays"):
            all_delays.extend(info["newly_contained_delays"])
        ep += 1

    # Count profile switches
    switches = sum(1 for t in range(1, len(profile_indices)) if profile_indices[t] != profile_indices[t-1])

    mean_cont = float(np.mean(containments)) if containments else np.nan
    mean_hfqr = float(np.mean(hfqrs))
    mean_churn = float(np.mean(churns))
    mean_delay = float(np.mean(all_delays)) if all_delays else np.nan

    sum_cont = float(np.sum(containments)) if containments else 0.0
    sum_hfqr = float(np.sum(hfqrs))
    sum_churn = float(np.sum(churns))
    sum_smooth = float(np.sum(action_diff_sqs))

    reward_r2 = sum_cont - (2.0 * sum_hfqr) - (0.1 * sum_churn) - (0.05 * sum_smooth)
    reward_r20 = sum_cont - (20.0 * sum_hfqr) - (0.1 * sum_churn) - (0.05 * sum_smooth)

    return {
        "containment": mean_cont,
        "HFQR": mean_hfqr,
        "churn": mean_churn,
        "mean_detection_delay": mean_delay,
        "reward_r2": reward_r2,
        "reward_r20": reward_r20,
        "profile_indices": profile_indices,
        "switches": switches,
        "attack_type": scenario_data["scenario_spec"]["attack_type"],
        "seed": scenario_data["scenario_spec"]["seed"],
    }


def _eval_oracle_single(sc: Dict[str, Any]) -> Dict[str, Any]:
    best_rew = -np.inf
    best_res = None
    for a in GRID_ALPHAS:
        for off in GRID_OFFSETS:
            T_H = float(np.clip(DEFAULT_HEALTHY_T + off, CLAMP_T_H_MIN, CLAMP_T_H_MAX))
            T_S = float(np.clip(DEFAULT_SUSPICIOUS_T + off, CLAMP_T_S_MIN, CLAMP_T_S_MAX))
            T_F = float(np.clip(DEFAULT_FAULTY_T + off, CLAMP_T_F_MIN, CLAMP_T_F_MAX))
            pol = make_static_policy(a, T_H, T_S, T_F)
            res = evaluate_policy_detailed(pol, sc)
            if res["reward_r2"] > best_rew:
                best_rew = res["reward_r2"]
                best_res = res
    return best_res


def evaluate_oracle_parallel(scenarios: List[Dict[str, Any]], max_workers: int = 4) -> List[Dict[str, Any]]:
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(_eval_oracle_single, scenarios))


def aggregate_scenario_runs(runs: List[Dict[str, Any]]) -> Dict[str, float]:
    conts = [r["containment"] for r in runs if not np.isnan(r["containment"])]
    delays = [r["mean_detection_delay"] for r in runs if not np.isnan(r["mean_detection_delay"])]
    return {
        "containment": float(np.mean(conts)) if conts else np.nan,
        "HFQR": float(np.mean([r["HFQR"] for r in runs])),
        "churn": float(np.mean([r["churn"] for r in runs])),
        "delay": float(np.mean(delays)) if delays else np.nan,
        "reward_r2": float(np.mean([r["reward_r2"] for r in runs])),
        "reward_r20": float(np.mean([r["reward_r20"] for r in runs])),
        "switches": float(np.mean([r["switches"] for r in runs])),
    }


def mean_ci95(values: List[float]) -> Tuple[float, float, float]:
    arr = np.array([v for v in values if not np.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    m = float(np.mean(arr))
    if len(arr) == 1:
        return m, m, m
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    ci = 1.96 * se
    return m, m - ci, m + ci


def run_v3_evaluation():
    print("=" * 110)
    print("DECENWATCH RL CONTROLLER RIGOROUS RE-EVALUATION SUITE (v3)")
    print("=" * 110)

    # 1. Load Scenarios
    specs = generate_specs_v2(n_per_type=40, epochs=60, N=20)
    train_specs = [s for s in specs if s.attack_type in TRAIN_ATTACKS]
    heldout_specs = [s for s in specs if s.attack_type in HELDOUT_ATTACKS]

    all_train_scenarios = [load_cache_v2(s) for s in train_specs]
    heldout_scenarios = [load_cache_v2(s) for s in heldout_specs]

    val_scenarios = []
    for sc in all_train_scenarios:
        seed = sc["scenario_spec"]["seed"]
        local_idx = (seed - 1000) % 40
        if local_idx >= 32:  # Last 20% of TRAIN seeds = validation split
            val_scenarios.append(sc)

    print(f"Loaded {len(val_scenarios)} TRAIN-Validation Scenarios (seeds held out from fitting)")
    print(f"Loaded {len(heldout_scenarios)} HELDOUT Scenarios (collusion, onoff)")

    # 2. Baselines
    pol_defaults = make_static_policy(DEFAULT_ALPHA, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T)
    T_H_grid = float(np.clip(DEFAULT_HEALTHY_T + 0.15, CLAMP_T_H_MIN, CLAMP_T_H_MAX))
    T_S_grid = float(np.clip(DEFAULT_SUSPICIOUS_T + 0.15, CLAMP_T_S_MIN, CLAMP_T_S_MAX))
    T_F_grid = float(np.clip(DEFAULT_FAULTY_T + 0.15, CLAMP_T_F_MIN, CLAMP_T_F_MAX))
    pol_grid = make_static_policy(0.50, T_H_grid, T_S_grid, T_F_grid)

    pid_policy = PIDPolicy(Kp=-1.0, Ki=-0.1, Kd=-0.2, target_churn=0.05, base_alpha=0.30)

    def evaluate_per_attack_static(scenarios: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results = []
        for sc in scenarios:
            att = sc["scenario_spec"]["attack_type"]
            cfg = PER_ATTACK_STATIC_MAP.get(att, {"alpha": 0.50, "offset": +0.15})
            off = cfg["offset"]
            a = cfg["alpha"]
            T_H = float(np.clip(DEFAULT_HEALTHY_T + off, CLAMP_T_H_MIN, CLAMP_T_H_MAX))
            T_S = float(np.clip(DEFAULT_SUSPICIOUS_T + off, CLAMP_T_S_MIN, CLAMP_T_S_MAX))
            T_F = float(np.clip(DEFAULT_FAULTY_T + off, CLAMP_T_F_MIN, CLAMP_T_F_MAX))
            pol = make_static_policy(a, T_H, T_S, T_F)
            results.append(evaluate_policy_detailed(pol, sc))
        return results

    print("\nEvaluating Standard Baselines...")
    res_def_val = [evaluate_policy_detailed(pol_defaults, sc) for sc in val_scenarios]
    res_def_ho = [evaluate_policy_detailed(pol_defaults, sc) for sc in heldout_scenarios]

    res_grid_val = [evaluate_policy_detailed(pol_grid, sc) for sc in val_scenarios]
    res_grid_ho = [evaluate_policy_detailed(pol_grid, sc) for sc in heldout_scenarios]

    res_pid_val = [evaluate_policy_detailed(pid_policy, sc) for sc in val_scenarios]
    res_pid_ho = [evaluate_policy_detailed(pid_policy, sc) for sc in heldout_scenarios]

    res_att_val = evaluate_per_attack_static(val_scenarios)
    res_att_ho = evaluate_per_attack_static(heldout_scenarios)

    print("Evaluating Oracle Parallel Upper Bound...")
    res_ora_val = evaluate_oracle_parallel(val_scenarios, max_workers=min(4, os.cpu_count() or 2))
    res_ora_ho = evaluate_oracle_parallel(heldout_scenarios, max_workers=min(4, os.cpu_count() or 2))

    # 3. Table of ALL 10 Constant Profiles
    print("\n" + "=" * 115)
    print("TABLE: ALL 10 CONSTANT PROFILES ON TRAIN-VAL AND HELDOUT")
    print("=" * 115)
    print(f"{'Profile':<24} | {'VAL R2':<9} | {'VAL R20':<9} | {'VAL Cont':<9} | {'HO R2':<9} | {'HO R20':<9} | {'HO Cont':<9} | {'HO HFQR':<9}")
    print("-" * 115)

    profile_val_results = {}
    profile_ho_results = {}
    best_const_val_idx = -1
    best_const_val_rew = -np.inf

    for idx, prof in enumerate(PROFILES):
        pol = make_static_policy(prof["alpha"], prof["T_H"], prof["T_S"], prof["T_F"])
        val_runs = [evaluate_policy_detailed(pol, sc) for sc in val_scenarios]
        ho_runs = [evaluate_policy_detailed(pol, sc) for sc in heldout_scenarios]

        agg_val = aggregate_scenario_runs(val_runs)
        agg_ho = aggregate_scenario_runs(ho_runs)

        profile_val_results[idx] = (val_runs, agg_val)
        profile_ho_results[idx] = (ho_runs, agg_ho)

        if agg_val["reward_r2"] > best_const_val_rew:
            best_const_val_rew = agg_val["reward_r2"]
            best_const_val_idx = idx

        p_name = f"P{idx}({prof['name'][:8]} {prof['alpha']:.2f},{prof['offset']:+.2f})"
        print(f"{p_name:<24} | {agg_val['reward_r2']:+7.2f}  | {agg_val['reward_r20']:+7.2f}  | {agg_val['containment']*100:5.1f}%   | {agg_ho['reward_r2']:+7.2f}  | {agg_ho['reward_r20']:+7.2f}  | {agg_ho['containment']*100:5.1f}%   | {agg_ho['HFQR']*100:5.2f}%")

    print("-" * 115)
    best_p = PROFILES[best_const_val_idx]
    print(f"BEST CONSTANT PROFILE CHOSEN ON TRAIN-VAL ONLY: P{best_const_val_idx} ({best_p['name']}, alpha={best_p['alpha']}, offset={best_p['offset']:+.2f})")
    best_const_ho_runs = profile_ho_results[best_const_val_idx][0]
    agg_best_const_ho = profile_ho_results[best_const_val_idx][1]
    print(f"  -> Held-Out Reward (R2): {agg_best_const_ho['reward_r2']:+.2f} | R20: {agg_best_const_ho['reward_r20']:+.2f} | Cont: {agg_best_const_ho['containment']*100:.1f}%")
    print("=" * 115)

    # 4. Load & Evaluate All Existing Checkpoints (5 seeds x 3 variants)
    seeds = [42, 43, 44, 45, 46]
    variants = [
        ("discrete_hfqr2", True, "Discrete PPO (w=2)"),
        ("discrete_hfqr20", True, "Discrete PPO (w=20)"),
        ("continuous_hfqr2", False, "Continuous PPO"),
    ]

    # Store: variant -> seed -> runs
    model_evals_val = defaultdict(dict)
    model_evals_ho = defaultdict(dict)

    print("\nEvaluating Existing 15 Checkpoints across Seeds...")
    for v_name, is_disc, display_name in variants:
        for s in seeds:
            ckpt_path = os.path.join(ARTIFACTS_DIR, f"{v_name}_seed{s}_best.pt")
            if not os.path.exists(ckpt_path):
                print(f"WARNING: Checkpoint {ckpt_path} not found!")
                continue

            if is_disc:
                model = DiscreteActorCritic(19, 10)
            else:
                model = ContinuousActorCritic(19, 4)

            model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
            model.eval()

            def make_eval_pol(m, disc):
                def pol(obs, info, ep):
                    with torch.no_grad():
                        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                        return m.get_deterministic_action(obs_t)
                return pol

            p_fn = make_eval_pol(model, is_disc)
            v_runs = [evaluate_policy_detailed(p_fn, sc) for sc in val_scenarios]
            h_runs = [evaluate_policy_detailed(p_fn, sc) for sc in heldout_scenarios]

            model_evals_val[v_name][s] = v_runs
            model_evals_ho[v_name][s] = h_runs

    # 5. Table: Per-Seed Rows and Mean +- 95% CI on HELDOUT and TRAIN-VAL
    print("\n" + "=" * 115)
    print("TABLE: DETAILED PER-SEED & AGGREGATE EVALUATION ON HELDOUT (N=80: collusion & onoff)")
    print("=" * 115)
    print(f"{'Policy / Seed':<30} | {'Reward (R2)':<14} | {'Reward (R20)':<14} | {'Containment':<12} | {'HFQR':<10} | {'Churn':<8} | {'Delay':<8} | {'Switches':<8}")
    print("-" * 115)

    # Baselines
    base_rows = [
        ("Static Defaults", res_def_ho),
        ("Static Grid Search (TRAIN)", res_grid_ho),
        ("PID Dynamic Controller", res_pid_ho),
        ("Per-Attack Static (TRAIN)", res_att_ho),
        (f"Best Constant (P{best_const_val_idx} on Val)", best_const_ho_runs),
        ("Per-Scenario Oracle Static", res_ora_ho),
    ]
    for b_name, b_runs in base_rows:
        agg = aggregate_scenario_runs(b_runs)
        print(f"{b_name:<30} | {agg['reward_r2']:+7.2f}        | {agg['reward_r20']:+7.2f}        | {agg['containment']*100:5.1f}%      | {agg['HFQR']*100:5.2f}%   | {agg['churn']:6.4f} | {agg['delay']:4.1f}   | {agg['switches']:4.1f}")
    print("-" * 115)

    # Per-seed rows
    grid_ho_r2 = aggregate_scenario_runs(res_grid_ho)["reward_r2"]
    oracle_ho_r2 = aggregate_scenario_runs(res_ora_ho)["reward_r2"]
    gap_denom = oracle_ho_r2 - grid_ho_r2

    gap_closures_by_variant = defaultdict(list)

    for v_name, is_disc, display_name in variants:
        seed_r2s = []
        seed_r20s = []
        seed_conts = []
        seed_hfqrs = []
        seed_churns = []
        seed_delays = []
        seed_switches = []

        print(f"--- {display_name} (5 Seeds) ---")
        for s in seeds:
            runs = model_evals_ho[v_name][s]
            agg = aggregate_scenario_runs(runs)
            seed_r2s.append(agg["reward_r2"])
            seed_r20s.append(agg["reward_r20"])
            seed_conts.append(agg["containment"])
            seed_hfqrs.append(agg["HFQR"])
            seed_churns.append(agg["churn"])
            seed_delays.append(agg["delay"])
            seed_switches.append(agg["switches"])

            gap_closure = ((agg["reward_r2"] - grid_ho_r2) / gap_denom) * 100.0 if gap_denom > 0 else 0.0
            gap_closures_by_variant[v_name].append(gap_closure)

            print(f"  Seed {s:<23} | {agg['reward_r2']:+7.2f}        | {agg['reward_r20']:+7.2f}        | {agg['containment']*100:5.1f}%      | {agg['HFQR']*100:5.2f}%   | {agg['churn']:6.4f} | {agg['delay']:4.1f}   | {agg['switches']:4.1f}")

        # Mean +- 95% CI across seeds
        m_r2, r2_lo, r2_hi = mean_ci95(seed_r2s)
        m_r20, r20_lo, r20_hi = mean_ci95(seed_r20s)
        m_cont, c_lo, c_hi = mean_ci95(seed_conts)
        m_hf, hf_lo, hf_hi = mean_ci95(seed_hfqrs)
        m_ch, ch_lo, ch_hi = mean_ci95(seed_churns)
        m_del, del_lo, del_hi = mean_ci95(seed_delays)
        m_sw, sw_lo, sw_hi = mean_ci95(seed_switches)

        summary_name = f"-> {display_name} MEAN (95% CI)"
        r2_str = f"{m_r2:+.2f} ± {m_r2 - r2_lo:.2f}"
        r20_str = f"{m_r20:+.2f} ± {m_r20 - r20_lo:.2f}"
        cont_str = f"{m_cont*100:.1f}±{(m_cont-c_lo)*100:.1f}%"
        hf_str = f"{m_hf*100:.2f}±{(m_hf-hf_lo)*100:.2f}%"

        print(f"  {summary_name:<28} | {r2_str:<14} | {r20_str:<14} | {cont_str:<12} | {hf_str:<10} | {m_ch:6.4f} | {m_del:4.1f}   | {m_sw:4.1f}")
        print("-" * 115)

    # 6. Per-Seed Gap Closure
    print("\n" + "=" * 115)
    print("PER-SEED GAP CLOSURE: (policy - grid) / (oracle - grid) ON HELDOUT SCENARIOS")
    print(f"Grid Baseline: {grid_ho_r2:+.2f} | Oracle Upper Bound: {oracle_ho_r2:+.2f} | Headroom Denominator: {gap_denom:.2f} pts")
    print("=" * 115)
    for v_name, is_disc, display_name in variants:
        gaps = gap_closures_by_variant[v_name]
        m_gap, g_lo, g_hi = mean_ci95(gaps)
        gap_strs = [f"Seed {s}: {gaps[i]:5.1f}%" for i, s in enumerate(seeds)]
        print(f"{display_name:<24}: Mean Gap Closure = {m_gap:5.1f}% (95% CI: [{g_lo:5.1f}%, {g_hi:5.1f}%])")
        print("  " + " | ".join(gap_strs))
    print("=" * 115)

    # 7. Profile Usage by Attack Type, Mean Switches, and Collapsed Seeds Analysis
    print("\n" + "=" * 115)
    print("PROFILE USAGE & SEED COLLAPSE AUDIT (Discrete PPO w=2, Seeds 42..46)")
    print("=" * 115)

    collapsed_seeds = []
    attacks_all = ["honest_only", "flaky", "blatant", "subtle_drift", "flapping", "collusion", "onoff"]

    for s in seeds:
        runs_s = model_evals_val["discrete_hfqr2"][s] + model_evals_ho["discrete_hfqr2"][s]
        runs_by_att = defaultdict(list)
        for r in runs_s:
            runs_by_att[r["attack_type"]].append(r)

        is_seed_collapsed = True
        print(f"\n--- SEED {s} Profile Distribution (% of Epochs) ---")
        print(f"{'Attack':<14} | " + " | ".join([f"P{i}({p['alpha']:.2f},{p['offset']:+.2f})" for i, p in enumerate(PROFILES)]))
        for att in attacks_all:
            sub_runs = runs_by_att.get(att, [])
            all_profs = []
            for r in sub_runs:
                all_profs.extend(r["profile_indices"])
            counts = np.bincount(all_profs, minlength=10)
            pcts = (counts / len(all_profs)) * 100.0 if all_profs else np.zeros(10)
            max_pct = float(np.max(pcts))
            if max_pct < 90.0:
                is_seed_collapsed = False

            row_str = f"{att:<14} | " + " | ".join([f"{pcts[i]:5.1f}%" for i in range(10)])
            print(row_str)

        mean_sw = np.mean([r["switches"] for r in runs_s])
        print(f"Seed {s} Mean Switches per 60-epoch Episode: {mean_sw:.2f} switches")
        print(f"Seed {s} Collapse Status (>90% on every attack type): {'COLLAPSED' if is_seed_collapsed else 'ACTIVE (State-Conditioned)'}")
        if is_seed_collapsed:
            collapsed_seeds.append(s)

    print("\n" + "=" * 115)
    print(f"TOTAL COLLAPSED SEEDS: {len(collapsed_seeds)} / {len(seeds)} seeds collapsed ({collapsed_seeds})")
    print("=" * 115)

    # 8. Paired Bootstrap Analysis over Scenarios
    print("\n" + "=" * 115)
    print("PAIRED BOOTSTRAP OVER HELD-OUT SCENARIOS (B = 10,000 Resamples)")
    print("Comparing PPO Seed-Mean against: (1) Static Defaults, (2) Grid Search, (3) Best Constant on Val")
    print("=" * 115)

    # Per-scenario seed-mean reward for Discrete PPO w=2
    n_ho = len(heldout_scenarios)
    ppo_mean_per_sc = np.zeros(n_ho, dtype=np.float64)
    grid_per_sc = np.array([r["reward_r2"] for r in res_grid_ho], dtype=np.float64)
    def_per_sc = np.array([r["reward_r2"] for r in res_def_ho], dtype=np.float64)
    best_const_per_sc = np.array([r["reward_r2"] for r in best_const_ho_runs], dtype=np.float64)

    for i in range(n_ho):
        ppo_mean_per_sc[i] = np.mean([model_evals_ho["discrete_hfqr2"][s][i]["reward_r2"] for s in seeds])

    rng = np.random.default_rng(42)
    B = 10000
    boot_diff_grid = np.empty(B, dtype=np.float64)
    boot_diff_const = np.empty(B, dtype=np.float64)
    boot_diff_def = np.empty(B, dtype=np.float64)

    for b in range(B):
        idx = rng.choice(n_ho, size=n_ho, replace=True)
        boot_diff_grid[b] = np.mean(ppo_mean_per_sc[idx] - grid_per_sc[idx])
        boot_diff_const[b] = np.mean(ppo_mean_per_sc[idx] - best_const_per_sc[idx])
        boot_diff_def[b] = np.mean(ppo_mean_per_sc[idx] - def_per_sc[idx])

    def print_boot_result(comp_name, diff_arr):
        m = float(np.mean(diff_arr))
        lo = float(np.percentile(diff_arr, 2.5))
        hi = float(np.percentile(diff_arr, 97.5))
        p_val = float(np.mean(diff_arr <= 0.0))
        beats_ci_above_zero = (lo > 0.0)
        print(f"PPO Seed-Mean vs {comp_name:<28}:")
        print(f"  * Mean Paired Difference: {m:+.2f} reward points")
        print(f"  * 95% Bootstrap CI:       [{lo:+.2f}, {hi:+.2f}]")
        print(f"  * One-sided p-value (<=0): {p_val:.4f}")
        print(f"  * CI Strictly Above Zero: {'YES (Statistically Superior)' if beats_ci_above_zero else 'NO'}\n")

    print_boot_result("Static Defaults", boot_diff_def)
    print_boot_result("Static Grid Search (TRAIN)", boot_diff_grid)
    print_boot_result(f"Best Constant Profile (P{best_const_val_idx})", boot_diff_const)
    print("=" * 115)


if __name__ == "__main__":
    run_v3_evaluation()

