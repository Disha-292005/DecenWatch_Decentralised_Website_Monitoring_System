"""
rl_v4/headroom_gate.py

Phase 0: Headroom Gate Evaluation
- Evaluates candidate static configurations and baselines in closed loop across VAL seeds (1500-1599).
- Measures:
    1. Best single static configuration across all scenarios.
    2. Per-scenario best static configuration (Scenario-optimal).
    3. Headroom gap = per-scenario best static - best single static.
    4. Bootstrap 95% Confidence Interval over scenarios (10,000 resamples).
    5. Attacker-specific optimal static configurations.
    6. Distinct optimal configuration count across attacker types.
- Gate Rule:
    Proceed ONLY if CI_low > 0 AND distinct optimal configurations >= 3.
    Otherwise write rl_v4/GATE_FAILED.md with full tables and STOP.
"""

import os
import sys
import json
import time
import random
import multiprocessing as mp
from typing import Dict, List, Tuple, Any
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_v4.env_closed import (
    ScenarioConfig,
    ThreatModel,
    build_scenario_config,
    DecenWatchEnvV4,
    ACTION_PROFILES,
    verify_engine_equivalence,
    PlattCalibrator,
)

# Ensure worker processes have PlattCalibrator in __main__
import __main__
setattr(__main__, "PlattCalibrator", PlattCalibrator)
from rl_v4.baselines import (
    StaticController,
    PIDController,
    GRID_ALPHAS,
    GRID_OFFSETS,
    run_episode,
)

# VAL Attack Types (conforming to Phase 0.3 split)
VAL_ATTACKS = [
    "blatant",
    "flapping",
    "periodic_onoff",
    "subtle_drift",      # failure_only & both (latency_only is held out)
    "slow_poison",
    "reactive",          # margin 0.05 and 0.30 (0.15 is held out)
    "flaky_only",
    "honest_only",
]

VAL_SEEDS = list(range(1500, 1600))  # 100 seeds


def generate_candidate_configs() -> List[Dict[str, Any]]:
    """Build list of all static candidate configurations to evaluate."""
    configs = []
    # 1. Static Grid (4 alphas x 7 offsets = 28 configs)
    for a in GRID_ALPHAS:
        for off in GRID_OFFSETS:
            configs.append({
                "id": f"grid_a{a:.2f}_off{off:+.2f}",
                "alpha": a,
                "offset": off,
                "slow_trigger": False,
                "type": "grid",
            })
    # 2. Discrete action profiles with slow_trigger=True (if not already covered)
    for p in ACTION_PROFILES:
        if p["slow_trigger"]:
            configs.append({
                "id": f"{p['name']}",
                "alpha": p["alpha"],
                "offset": p["offset"],
                "slow_trigger": True,
                "type": "profile_slow",
            })
    return configs


def build_val_scenarios() -> List[ScenarioConfig]:
    """Build deterministic list of 100 VAL scenarios across allowed attack types."""
    scenarios = []
    for i, seed in enumerate(VAL_SEEDS):
        att_role = VAL_ATTACKS[i % len(VAL_ATTACKS)]
        cfg = build_scenario_config(seed, att_role, threat_model=ThreatModel.REPUTATION_ONLY)
        # Ensure held-out variants are excluded from VAL
        if att_role == "subtle_drift":
            rng = random.Random(seed)
            cfg.attack_params["subtle_variant"] = rng.choice(["failure_only", "both"])
        elif att_role == "reactive":
            rng = random.Random(seed)
            cfg.attack_params["margin"] = rng.choice([0.05, 0.30])
        scenarios.append(cfg)
    return scenarios


# Worker process initializer
_global_env = None

def _worker_init():
    global _global_env
    import sys
    sys.modules['__main__'].PlattCalibrator = PlattCalibrator
    # Single torch thread per worker
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    _global_env = DecenWatchEnvV4()


def _eval_scenario_worker(args) -> Dict[str, Any]:
    global _global_env
    scenario_cfg, candidate_configs = args
    if _global_env is None:
        _global_env = DecenWatchEnvV4()

    results_by_config = {}
    for c in candidate_configs:
        ctrl = StaticController(alpha=c["alpha"], offset=c["offset"], slow_trigger=c["slow_trigger"], name=c["id"])
        res = run_episode(_global_env, scenario_cfg, ctrl)
        results_by_config[c["id"]] = res

    # Also evaluate PID baseline
    pid_ctrl = PIDController()
    pid_res = run_episode(_global_env, scenario_cfg, pid_ctrl)
    results_by_config["pid_controller"] = pid_res

    return {
        "scenario_id": scenario_cfg.scenario_id,
        "seed": scenario_cfg.seed,
        "attacker_role": scenario_cfg.attacker_role,
        "results": results_by_config,
    }


def bootstrap_ci(values: List[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float]:
    """Computes mean and 95% bootstrap confidence interval."""
    arr = np.array(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if len(arr) <= 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return mean_val, float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def run_headroom_gate():
    print("=" * 105)
    print("PHASE 0: HEADROOM GATE EVALUATION")
    print("=" * 105)

    # 1. Verify engine equivalence
    print("Step 0.1: Verifying simulator equivalence against node_service consensus engine...")
    equiv_ok = verify_engine_equivalence()
    assert equiv_ok, "Engine equivalence check failed!"
    print("  Engine verification: PASSED (exact match to < 1e-9)\n")

    # 2. Setup candidate configs and scenarios
    candidates = generate_candidate_configs()
    val_scenarios = build_val_scenarios()
    print(f"Evaluating {len(candidates)} candidate configurations across {len(val_scenarios)} VAL scenarios (seeds 1500-1599)...")

    # 3. Parallel closed-loop evaluation
    start_time = time.time()
    n_workers = min(10, os.cpu_count() or 4)
    print(f"Dispatching to {n_workers} multiprocessing worker processes...")

    tasks = [(s, candidates) for s in val_scenarios]
    with mp.Pool(processes=n_workers, initializer=_worker_init) as pool:
        all_evals = pool.map(_eval_scenario_worker, tasks)

    elapsed = time.time() - start_time
    print(f"Evaluation complete in {elapsed:.2f} s ({elapsed / len(val_scenarios):.3f} s/scenario)\n")

    # 4. Analyze results
    config_ids = [c["id"] for c in candidates]
    scenario_rewards: Dict[str, Dict[str, float]] = {}  # scenario_id -> {config_id: total_reward}
    scenario_roles: Dict[str, str] = {}

    for item in all_evals:
        sid = item["scenario_id"]
        role = item["attacker_role"]
        scenario_roles[sid] = role
        scenario_rewards[sid] = {}
        for cid, res in item["results"].items():
            scenario_rewards[sid][cid] = res["total_reward"]

    # Overall mean reward per configuration across all scenarios
    mean_reward_per_config = {}
    for cid in config_ids:
        scores = [scenario_rewards[sid][cid] for sid in scenario_rewards]
        mean_reward_per_config[cid] = float(np.mean(scores))

    # Identify best single static config
    best_single_config_id = max(mean_reward_per_config, key=mean_reward_per_config.get)
    best_single_reward = mean_reward_per_config[best_single_config_id]
    defaults_reward = mean_reward_per_config["grid_a0.30_off+0.00"]

    print(f"Static Defaults Reward (alpha=0.30, off=0.00): {defaults_reward:.4f}")
    print(f"Best Single Static Config: {best_single_config_id} with Mean Reward = {best_single_reward:.4f}")

    # 5. Compute Per-Scenario Best Static & Headroom Gap
    gaps = []
    scenario_best_rewards = []
    single_best_rewards = []

    for sid in scenario_rewards:
        r_single = scenario_rewards[sid][best_single_config_id]
        r_best = max(scenario_rewards[sid][cid] for cid in config_ids)
        gap = r_best - r_single
        gaps.append(gap)
        scenario_best_rewards.append(r_best)
        single_best_rewards.append(r_single)

    mean_gap, gap_ci_low, gap_ci_high = bootstrap_ci(gaps, n_boot=10000, seed=42)
    print("\nHeadroom Gap Analysis:")
    print(f"  Mean Scenario-Optimal Reward : {float(np.mean(scenario_best_rewards)):.4f}")
    print(f"  Mean Best Single Static Reward: {best_single_reward:.4f}")
    print(f"  Mean Headroom Gap            : {mean_gap:.4f} (95% CI: [{gap_ci_low:.4f}, {gap_ci_high:.4f}])")

    # 6. Analyze Best Static Config by Attacker Role
    unique_roles = sorted(set(scenario_roles.values()))
    role_best_configs = {}
    role_tables = []

    print("\nOptimal Static Configuration by Attacker Type:")
    print(f"{'Attacker Role':<25} | {'Best Static Config':<28} | {'Best Reward':<12} | {'Default Reward':<14} | {'Gain':<10}")
    print("-" * 105)

    for role in unique_roles:
        r_sids = [sid for sid, r in scenario_roles.items() if r == role]
        role_mean_rewards = {}
        for cid in config_ids:
            role_mean_rewards[cid] = float(np.mean([scenario_rewards[sid][cid] for sid in r_sids]))

        best_cid_role = max(role_mean_rewards, key=role_mean_rewards.get)
        best_rew_role = role_mean_rewards[best_cid_role]
        def_rew_role = role_mean_rewards["grid_a0.30_off+0.00"]
        gain = best_rew_role - def_rew_role
        role_best_configs[role] = best_cid_role

        print(f"{role:<25} | {best_cid_role:<28} | {best_rew_role:<12.4f} | {def_rew_role:<14.4f} | {gain:<+10.4f}")
        role_tables.append({
            "attacker_role": role,
            "best_config": best_cid_role,
            "best_reward": best_rew_role,
            "default_reward": def_rew_role,
            "gain": gain,
            "n_scenarios": len(r_sids),
        })

    distinct_best_configs = set(role_best_configs.values())
    n_distinct = len(distinct_best_configs)
    print("-" * 105)
    print(f"Distinct optimal static configurations across attacker types: {n_distinct} (distinct configs: {distinct_best_configs})")

    # 7. Check Gate Conditions
    # Gate Condition: CI strictly above zero AND distinct configs >= 3
    ci_strictly_above_zero = (gap_ci_low > 1e-4)
    diverse_configs = (n_distinct >= 3)
    gate_passed = ci_strictly_above_zero and diverse_configs

    print("\n" + "=" * 105)
    print(f"HEADROOM GATE CRITERIA CHECK:")
    print(f"  Criterion 1: Bootstrap 95% CI strictly above zero -> {'PASS' if ci_strictly_above_zero else 'FAIL'} (CI=[{gap_ci_low:.4f}, {gap_ci_high:.4f}])")
    print(f"  Criterion 2: Best static config differs across >= 3 attacker types -> {'PASS' if diverse_configs else 'FAIL'} (Count={n_distinct})")
    print(f"OVERALL GATE VERDICT: {'PASSED (Proceed to Phase 1-5 Training)' if gate_passed else 'FAILED (STOP - No Training)'}")
    print("=" * 105 + "\n")

    # 8. Save Artifacts
    artifacts_dir = os.path.join(REPO_ROOT, "rl_v4", "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    results_payload = {
        "gate_passed": gate_passed,
        "n_val_scenarios": len(val_scenarios),
        "best_single_config_id": best_single_config_id,
        "best_single_reward": best_single_reward,
        "defaults_reward": defaults_reward,
        "mean_gap": mean_gap,
        "gap_ci_95": [gap_ci_low, gap_ci_high],
        "ci_strictly_above_zero": ci_strictly_above_zero,
        "n_distinct_role_configs": n_distinct,
        "distinct_configs": list(distinct_best_configs),
        "role_best_configs": role_best_configs,
        "role_tables": role_tables,
        "all_eval_summary": {
            cid: {
                "mean_reward": mean_reward_per_config[cid],
                "mean_r_containment": float(np.mean([item["results"][cid]["reward_containment"] for item in all_evals])),
                "mean_r_honest_fq": float(np.mean([item["results"][cid]["reward_honest_fq"] for item in all_evals])),
                "mean_r_flaky_fq": float(np.mean([item["results"][cid]["reward_flaky_fq"] for item in all_evals])),
                "mean_r_action_delta": float(np.mean([item["results"][cid]["reward_action_delta"] for item in all_evals])),
                "mean_containment": float(np.mean([item["results"][cid]["containment"] for item in all_evals])),
                "mean_honest_fq": float(np.mean([item["results"][cid]["honest_false_quar"] for item in all_evals])),
                "mean_flaky_fq": float(np.mean([item["results"][cid]["flaky_false_quar"] for item in all_evals])),
                "mean_delay": float(np.mean([item["results"][cid]["detection_delay"] for item in all_evals])),
            }
            for cid in config_ids
        }
    }

    results_file = os.path.join(artifacts_dir, "headroom_results.json")
    with open(results_file, "w") as f:
        json.dump(results_payload, f, indent=2)
    print(f"Saved headroom analysis results to {results_file}")

    # 9. Update LOG.md and handle Gate Failure if applicable
    log_file = os.path.join(REPO_ROOT, "rl_v4", "LOG.md")
    with open(log_file, "a") as f:
        f.write("\n## Phase 0: Headroom Gate Results\n")
        f.write(f"- Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- Engine Equivalence: PASSED (exact match < 1e-9)\n")
        f.write(f"- Evaluated Scenarios: {len(val_scenarios)} across {len(VAL_ATTACKS)} attacker types (seeds 1500-1599)\n")
        f.write(f"- Static Defaults Reward: {defaults_reward:.4f}\n")
        f.write(f"- Best Single Static Config: `{best_single_config_id}` (Mean Reward: {best_single_reward:.4f})\n")
        f.write(f"- Mean Headroom Gap: {mean_gap:.4f} (95% CI: [{gap_ci_low:.4f}, {gap_ci_high:.4f}])\n")
        f.write(f"- Distinct Optimal Configs Across Roles: {n_distinct}\n")
        f.write(f"- Gate Verdict: **{'PASSED' if gate_passed else 'FAILED'}**\n\n")
        f.write("### Optimal Configuration per Attacker Type (VAL)\n\n")
        f.write("| Attacker Role | Best Static Config | Best Reward | Defaults Reward | Gain |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: |\n")
        for row in role_tables:
            f.write(f"| {row['attacker_role']} | `{row['best_config']}` | {row['best_reward']:.4f} | {row['default_reward']:.4f} | {row['gain']:+.4f} |\n")
        f.write("\n---\n")

    if not gate_passed:
        gate_failed_file = os.path.join(REPO_ROOT, "rl_v4", "GATE_FAILED.md")
        with open(gate_failed_file, "w") as f:
            f.write("# Phase 0 Headroom Gate Failure Report\n\n")
            f.write("The closed-loop headroom gate **FAILED**. As per the specification, training is halted.\n\n")
            f.write("## Gate Criteria Checklist\n")
            f.write(f"1. **Bootstrap 95% CI Strictly Above Zero**: {'PASS' if ci_strictly_above_zero else 'FAIL'} (CI=[{gap_ci_low:.4f}, {gap_ci_high:.4f}])\n")
            f.write(f"2. **Best Static Config Differs Across >= 3 Attacker Types**: {'PASS' if diverse_configs else 'FAIL'} (Count={n_distinct})\n\n")
            f.write("## Detailed Tables\n\n")
            f.write(f"- Best Single Static Configuration: `{best_single_config_id}`\n")
            f.write(f"- Mean Headroom Gap: {mean_gap:.4f}\n\n")
            f.write("### Per-Role Breakdown\n\n")
            f.write("| Attacker Role | Best Static Config | Best Reward | Defaults Reward | Gain |\n")
            f.write("| :--- | :--- | :---: | :---: | :---: |\n")
            for row in role_tables:
                f.write(f"| {row['attacker_role']} | `{row['best_config']}` | {row['best_reward']:.4f} | {row['default_reward']:.4f} | {row['gain']:+.4f} |\n")
        print(f"Gate failed. Wrote failure documentation to {gate_failed_file}")
    else:
        gate_failed_file = os.path.join(REPO_ROOT, "rl_v4", "GATE_FAILED.md")
        if os.path.exists(gate_failed_file):
            os.remove(gate_failed_file)

    return gate_passed, results_payload


if __name__ == "__main__":
    passed, res = run_headroom_gate()
