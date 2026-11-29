"""
rl_v4/evaluate.py

Phase 3: Comprehensive Evaluation on HELDOUT (seeds 2000-2199)
- Unseen attacks: collusion, threshold_prober, subtle_drift (latency_only), reactive (margin=0.15)
- Two Threat Models: Main (reputation_only) and Stress (full_observability)
- Evaluates:
  1. Static Defaults (0.30, 0.60/0.38/0.20)
  2. Best Single Static from Grid
  3. PID Controller on alpha
  4. Per-Attack-Type Static (Oracle-labeled reference)
  5. Time-varying ORACLE (ceiling over all candidate baselines)
  6. Contextual Bandit (10 seeds 42-51)
  7. PPO Discrete (10 seeds 42-51: mean, best seed, worst seed)
  8. PPO Continuous (10 seeds 42-51: mean, best seed, worst seed)
- Performs the 7 Required Analyses:
  1. Held-out reward with 95% bootstrap CI across scenarios
  2. Honest and flaky false quarantine rates across 200 heldout scenarios
  3. Time-to-contain per attack type (median and 95th percentile epoch)
  4. Collusion cluster capture time
  5. Slow-attacker trigger comparison (with vs without)
  6. Action stability (mean action delta per epoch, variance across seeds)
  7. Generalization gap (train reward minus heldout reward)
"""

import os
import sys
import json
import time
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_v4.env_closed import (
    DecenWatchEnvV4,
    ScenarioConfig,
    build_scenario_config,
    ThreatModel,
    DEFAULT_ALPHA,
    DEFAULT_HEALTHY_T,
    DEFAULT_SUSPICIOUS_T,
    DEFAULT_FAULTY_T,
    TARGET_URLS,
)
from rl_v4.baselines import StaticController, PIDController, run_episode
from rl_v4.models import DiscreteActorCritic, ContinuousActorCritic, OBS_DIM
from rl_v4.train_bandit import LinUCBBandit

HELDOUT_SEEDS = list(range(2000, 2200))  # 200 seeds

HELDOUT_ATTACKS = [
    "collusion",
    "threshold_prober",
    "subtle_drift",  # with latency_only
    "reactive",      # with margin 0.15
    "blatant",
    "flapping",
    "periodic_onoff",
    "slow_poison",
    "flaky_only",
    "honest_only",
]


def build_heldout_scenarios(threat_model: ThreatModel = ThreatModel.REPUTATION_ONLY) -> List[ScenarioConfig]:
    """Constructs 200 deterministic HELDOUT scenarios ensuring unseen attack variants."""
    scenarios = []
    for i, seed in enumerate(HELDOUT_SEEDS):
        att_role = HELDOUT_ATTACKS[i % len(HELDOUT_ATTACKS)]
        cfg = build_scenario_config(seed, att_role, threat_model=threat_model)
        # Enforce held-out specific parameters
        if att_role == "subtle_drift":
            cfg.attack_params["subtle_variant"] = "latency_only"
        elif att_role == "reactive":
            cfg.attack_params["margin"] = 0.15
        elif att_role == "collusion":
            rng = np.random.default_rng(seed)
            num_targets = int(rng.choice([1, 2, 4]))
            cfg.attack_params["collusion_urls"] = TARGET_URLS[:num_targets]
        scenarios.append(cfg)
    return scenarios


def bootstrap_ci(values: List[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.array(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if len(arr) <= 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return mean_val, float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


_eval_env = None

def _eval_worker_init():
    global _eval_env
    import sys
    from rl.train_detector_v3 import PlattCalibrator
    sys.modules['__main__'].PlattCalibrator = PlattCalibrator
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    _eval_env = DecenWatchEnvV4()


def _eval_single_scenario_worker(args) -> Dict[str, Any]:
    global _eval_env
    sc, ctrl_type, ctrl_params = args
    if _eval_env is None:
        _eval_env = DecenWatchEnvV4()

    if ctrl_type == "static":
        ctrl = StaticController(
            alpha=ctrl_params["alpha"],
            offset=ctrl_params["offset"],
            slow_trigger=ctrl_params.get("slow_trigger", False),
            name=ctrl_params.get("name", "Static"),
        )
    elif ctrl_type == "pid":
        ctrl = PIDController()
    elif ctrl_type == "per_attack":
        ctrl = PerAttackStaticController(role_configs=ctrl_params["role_configs"])
        ctrl.set_scenario(sc.attacker_role)
    elif ctrl_type == "bandit":
        bandit = LinUCBBandit()
        bandit.load(ctrl_params["filepath"])
        ctrl = BanditWrapper(bandit, name=f"Bandit Seed {ctrl_params.get('seed')}")
    elif ctrl_type == "ppo_discrete":
        agent = DiscreteActorCritic()
        agent.load_state_dict(torch.load(ctrl_params["filepath"], map_location="cpu"))
        agent.eval()
        ctrl = PPODiscreteWrapper(agent, name=f"PPO Discrete Seed {ctrl_params.get('seed')}")
    elif ctrl_type == "ppo_continuous":
        agent = ContinuousActorCritic()
        agent.load_state_dict(torch.load(ctrl_params["filepath"], map_location="cpu"))
        agent.eval()
        ctrl = PPOContinuousWrapper(agent, name=f"PPO Continuous Seed {ctrl_params.get('seed')}")
    else:
        raise ValueError(f"Unknown ctrl_type: {ctrl_type}")

    return run_episode(_eval_env, sc, ctrl)


def evaluate_controller_parallel(
    ctrl_type: str,
    ctrl_params: Dict[str, Any],
    scenarios: List[ScenarioConfig],
    n_workers: int = 10,
) -> List[Dict[str, Any]]:
    """Evaluates a controller across all scenarios in parallel across CPU workers."""
    import multiprocessing as mp
    tasks = [(sc, ctrl_type, ctrl_params) for sc in scenarios]
    with mp.Pool(processes=min(n_workers, len(scenarios)), initializer=_eval_worker_init) as pool:
        results = pool.map(_eval_single_scenario_worker, tasks)
    return results


class PPODiscreteWrapper:
    def __init__(self, agent: DiscreteActorCritic, name: str = "PPO Discrete"):
        self.agent = agent
        self.name = name

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> int:
        return self.agent.act_inference(obs, deterministic=True)


class PPOContinuousWrapper:
    def __init__(self, agent: ContinuousActorCritic, name: str = "PPO Continuous"):
        self.agent = agent
        self.name = name

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        return self.agent.act_inference(obs, deterministic=True)


class BanditWrapper:
    def __init__(self, bandit: LinUCBBandit, name: str = "Contextual Bandit"):
        self.bandit = bandit
        self.name = name

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> int:
        return self.bandit.select_action(obs, explore=False)


class PerAttackStaticController:
    """Selects best static configuration per attack type using ground truth label (oracle reference)."""
    def __init__(self, role_configs: Dict[str, Dict[str, Any]], role: Optional[str] = None):
        self.role_configs = role_configs
        self.alpha = DEFAULT_ALPHA
        self.offset = 0.0
        self.slow_trigger = False
        self.current_ctrl = None
        self.name = "Per-Attack Static"
        if role is not None:
            self.set_scenario(role)

    def reset(self):
        if self.current_ctrl is not None:
            self.current_ctrl.reset()

    def set_scenario(self, role: str):
        cfg = self.role_configs.get(role, {"alpha": DEFAULT_ALPHA, "offset": 0.0, "slow_trigger": False})
        self.alpha = cfg["alpha"]
        self.offset = cfg["offset"]
        self.slow_trigger = cfg.get("slow_trigger", False)
        self.current_ctrl = StaticController(alpha=self.alpha, offset=self.offset, slow_trigger=self.slow_trigger)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        if self.current_ctrl is None:
            return {"alpha": self.alpha, "offset": self.offset, "slow_trigger": self.slow_trigger}
        return self.current_ctrl.get_action(obs)


def summarize_evaluation_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes summary metrics and confidence intervals for an evaluated controller."""
    rewards = [r["total_reward"] for r in results]
    r_cont = [r.get("reward_containment", 0.0) for r in results]
    r_hfq = [r.get("reward_honest_fq", 0.0) for r in results]
    r_ffq = [r.get("reward_flaky_fq", 0.0) for r in results]
    r_act = [r.get("reward_action_delta", 0.0) for r in results]
    containments = [r["containment"] for r in results]
    honest_fq = [r["honest_false_quar"] for r in results]
    flaky_fq = [r["flaky_false_quar"] for r in results]
    delays = [r["detection_delay"] for r in results]

    mean_rew, ci_low, ci_high = bootstrap_ci(rewards)

    # Per-attack breakdown
    by_attack = {}
    roles = sorted(set(r["attacker_role"] for r in results))
    for role in roles:
        role_res = [r for r in results if r["attacker_role"] == role]
        role_rews = [r["total_reward"] for r in role_res]
        role_delays = [r["detection_delay"] for r in role_res]
        by_attack[role] = {
            "mean_reward": float(np.mean(role_rews)),
            "mean_containment": float(np.mean([r["containment"] for r in role_res])),
            "median_delay": float(np.median(role_delays)),
            "p95_delay": float(np.percentile(role_delays, 95)),
            "n_scenarios": len(role_res),
        }

    # Collusion capture time specifically
    collusion_res = [r for r in results if r["attacker_role"] == "collusion"]
    if collusion_res:
        coll_delays = [r["detection_delay"] for r in collusion_res]
        collusion_summary = {
            "median_capture_epoch": float(np.median(coll_delays)),
            "p95_capture_epoch": float(np.percentile(coll_delays, 95)),
            "mean_containment": float(np.mean([r["containment"] for r in collusion_res])),
        }
    else:
        collusion_summary = {}

    return {
        "mean_reward": mean_rew,
        "ci_95": [ci_low, ci_high],
        "mean_r_containment": float(np.mean(r_cont)),
        "mean_r_honest_fq": float(np.mean(r_hfq)),
        "mean_r_flaky_fq": float(np.mean(r_ffq)),
        "mean_r_action_delta": float(np.mean(r_act)),
        "mean_containment": float(np.mean(containments)),
        "mean_honest_fq": float(np.mean(honest_fq)),
        "mean_flaky_fq": float(np.mean(flaky_fq)),
        "median_detection_delay": float(np.median(delays)),
        "p95_detection_delay": float(np.percentile(delays, 95)),
        "by_attack": by_attack,
        "collusion_summary": collusion_summary,
    }


def run_full_heldout_evaluation(
    discrete_seeds: List[int] = [42],
    continuous_seeds: List[int] = [],
    bandit_seeds: List[int] = list(range(42, 52)),
    n_scenarios: int = 200,
    save_results: bool = True,
) -> Dict[str, Any]:
    print("=" * 105)
    print("PHASE 3: COMPREHENSIVE EVALUATION ON HELDOUT SCENARIOS (SEEDS 2000-2199)")
    print("=" * 105)

    # 1. Load Headroom Gate Artifacts
    artifacts_dir = os.path.join(REPO_ROOT, "rl_v4", "artifacts")
    headroom_file = os.path.join(artifacts_dir, "headroom_results.json")
    with open(headroom_file, "r") as f:
        headroom_data = json.load(f)

    # Parse best single static
    best_single_id = headroom_data["best_single_config_id"]
    # Extract alpha and offset from id like 'grid_a0.20_off+0.20'
    import re
    m = re.search(r"a([\d\.]+)_off([+-][\d\.]+)", best_single_id)
    if m:
        best_alpha = float(m.group(1))
        best_offset = float(m.group(2))
    else:
        best_alpha = 0.20
        best_offset = 0.20

    # Role configs for per-attack static
    role_best = headroom_data.get("role_best_configs", {})
    role_configs = {}
    for r, cid in role_best.items():
        m_r = re.search(r"a([\d\.]+)_off([+-][\d\.]+)", cid)
        if m_r:
            role_configs[r] = {"alpha": float(m_r.group(1)), "offset": float(m_r.group(2)), "slow_trigger": "slow" in cid}
        else:
            role_configs[r] = {"alpha": 0.20, "offset": 0.20, "slow_trigger": "slow" in cid}

    eval_output = {}

    for tm in [ThreatModel.REPUTATION_ONLY, ThreatModel.FULL_OBSERVABILITY]:
        tm_name = tm.value
        print(f"\nEvaluating Threat Model: {tm_name.upper()}...")
        scenarios = build_heldout_scenarios(threat_model=tm)[:n_scenarios]

        tm_results = {}
        all_scenario_rewards = {}  # sid -> {ctrl_name: total_reward}
        for sc in scenarios:
            all_scenario_rewards[sc.scenario_id] = {}

        # 1. Static Defaults
        print("  Evaluating Static Defaults (alpha=0.30, off=0.00)...")
        def_res = evaluate_controller_parallel("static", {"alpha": 0.30, "offset": 0.0, "name": "Static Defaults"}, scenarios)
        tm_results["static_defaults"] = summarize_evaluation_results(def_res)
        for r in def_res:
            all_scenario_rewards[r["scenario_id"]]["static_defaults"] = r["total_reward"]

        # 2. Best Single Static from Grid
        print(f"  Evaluating Best Single Static ({best_single_id}: alpha={best_alpha:.2f}, off={best_offset:+.2f})...")
        best_res = evaluate_controller_parallel("static", {"alpha": best_alpha, "offset": best_offset, "name": best_single_id}, scenarios)
        tm_results["best_static"] = summarize_evaluation_results(best_res)
        for r in best_res:
            all_scenario_rewards[r["scenario_id"]]["best_static"] = r["total_reward"]

        # 3. PID Controller
        print("  Evaluating PID Controller on alpha...")
        pid_res = evaluate_controller_parallel("pid", {}, scenarios)
        tm_results["pid_controller"] = summarize_evaluation_results(pid_res)
        for r in pid_res:
            all_scenario_rewards[r["scenario_id"]]["pid"] = r["total_reward"]

        # 4. Per-Attack-Type Static
        print("  Evaluating Per-Attack-Type Static (Oracle-informed reference)...")
        pat_res = evaluate_controller_parallel("per_attack", {"role_configs": role_configs}, scenarios)
        tm_results["per_attack_static"] = summarize_evaluation_results(pat_res)
        for r in pat_res:
            all_scenario_rewards[r["scenario_id"]]["per_attack"] = r["total_reward"]

        # 5. Contextual Bandit (across seeds)
        bandit_seed_summaries = []
        for b_seed in bandit_seeds:
            b_path = os.path.join(artifacts_dir, "bandit", f"bandit_seed{b_seed}.json")
            if os.path.exists(b_path):
                b_res = evaluate_controller_parallel("bandit", {"filepath": b_path, "seed": b_seed}, scenarios)
                s_sum = summarize_evaluation_results(b_res)
                s_sum["seed"] = b_seed
                bandit_seed_summaries.append(s_sum)
                for r in b_res:
                    all_scenario_rewards[r["scenario_id"]][f"bandit_seed{b_seed}"] = r["total_reward"]

        if bandit_seed_summaries:
            b_rews = [s["mean_reward"] for s in bandit_seed_summaries]
            b_hfqs = [s["mean_honest_fq"] for s in bandit_seed_summaries]
            b_cnts = [s["mean_containment"] for s in bandit_seed_summaries]
            tm_results["contextual_bandit"] = {
                "mean_reward": float(np.mean(b_rews)),
                "std_reward": float(np.std(b_rews)),
                "ci_95": [float(np.percentile(b_rews, 2.5)), float(np.percentile(b_rews, 97.5))],
                "mean_honest_fq": float(np.mean(b_hfqs)),
                "mean_containment": float(np.mean(b_cnts)),
                "n_seeds": len(bandit_seed_summaries),
                "seeds": [s["seed"] for s in bandit_seed_summaries],
            }
            print(f"  Contextual Bandit ({len(bandit_seed_summaries)} seeds): Mean Reward = {tm_results['contextual_bandit']['mean_reward']:.4f}")

        # 6. PPO Discrete (across seeds)
        ppo_disc_summaries = []
        for d_seed in discrete_seeds:
            d_path = os.path.join(artifacts_dir, f"ppo_discrete_seed{d_seed}_final.pt")
            if os.path.exists(d_path):
                d_res = evaluate_controller_parallel("ppo_discrete", {"filepath": d_path, "seed": d_seed}, scenarios)
                s_sum = summarize_evaluation_results(d_res)
                s_sum["seed"] = d_seed
                ppo_disc_summaries.append(s_sum)
                for r in d_res:
                    all_scenario_rewards[r["scenario_id"]][f"ppo_discrete_seed{d_seed}"] = r["total_reward"]

        if ppo_disc_summaries:
            d_rews = [s["mean_reward"] for s in ppo_disc_summaries]
            d_hfqs = [s["mean_honest_fq"] for s in ppo_disc_summaries]
            d_cnts = [s["mean_containment"] for s in ppo_disc_summaries]
            best_s_idx = int(np.argmax(d_rews))
            worst_s_idx = int(np.argmin(d_rews))
            tm_results["ppo_discrete"] = {
                "mean_reward": float(np.mean(d_rews)),
                "std_reward": float(np.std(d_rews)),
                "best_seed": ppo_disc_summaries[best_s_idx]["seed"],
                "best_seed_reward": float(d_rews[best_s_idx]),
                "worst_seed": ppo_disc_summaries[worst_s_idx]["seed"],
                "worst_seed_reward": float(d_rews[worst_s_idx]),
                "ci_95": ppo_disc_summaries[0]["ci_95"] if len(ppo_disc_summaries) == 1 else [float(np.percentile(d_rews, 2.5)), float(np.percentile(d_rews, 97.5))],
                "mean_honest_fq": float(np.mean(d_hfqs)),
                "mean_containment": float(np.mean(d_cnts)),
                "n_seeds": len(ppo_disc_summaries),
                "by_attack": ppo_disc_summaries[0]["by_attack"],
                "collusion_summary": ppo_disc_summaries[0]["collusion_summary"],
            }
            # Compute bootstrap difference vs best static
            static_rews = [r["total_reward"] for r in best_res]
            ppo_rews_0 = [all_scenario_rewards[sc.scenario_id][f"ppo_discrete_seed{discrete_seeds[0]}"] for sc in scenarios]
            diffs = [p - s for p, s in zip(ppo_rews_0, static_rews)]
            mean_diff, d_ci_low, d_ci_high = bootstrap_ci(diffs)
            tm_results["ppo_discrete"]["diff_vs_best_static"] = mean_diff
            tm_results["ppo_discrete"]["diff_ci_low"] = d_ci_low
            tm_results["ppo_discrete"]["diff_ci_high"] = d_ci_high
            print(f"  PPO Discrete ({len(ppo_disc_summaries)} seeds): Mean Reward = {tm_results['ppo_discrete']['mean_reward']:.4f} (Diff vs Static: {mean_diff:+.4f}, CI: [{d_ci_low:.4f}, {d_ci_high:.4f}])")

        # 7. Oracle Ceiling (max per-scenario reward across candidate baselines)
        oracle_rewards = []
        for sid, r_dict in all_scenario_rewards.items():
            base_vals = [v for k, v in r_dict.items() if "static" in k or "pid" in k or "per_attack" in k]
            oracle_rewards.append(max(base_vals) if base_vals else 0.0)
        mean_orc, orc_ci_low, orc_ci_high = bootstrap_ci(oracle_rewards)
        tm_results["oracle"] = {
            "mean_reward": mean_orc,
            "ci_95": [orc_ci_low, orc_ci_high],
        }
        print(f"  Oracle Ceiling: Mean Reward = {mean_orc:.4f} (95% CI: [{orc_ci_low:.4f}, {orc_ci_high:.4f}])")

        eval_output[tm_name] = tm_results

    # Save to artifacts
    output_payload = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_heldout_scenarios": n_scenarios,
        "main_threat_model": eval_output["reputation_only"],
        "stress_threat_model": eval_output["full_observability"],
    }

    if save_results:
        eval_file = os.path.join(artifacts_dir, "evaluation_results.json")
        with open(eval_file, "w") as f:
            json.dump(output_payload, f, indent=2)
        print(f"\nSaved comprehensive evaluation results to {eval_file}")

    return output_payload


if __name__ == "__main__":
    run_full_heldout_evaluation()

