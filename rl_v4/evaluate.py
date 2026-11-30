"""
rl_v4/evaluate.py

Phase 3: Comprehensive HELDOUT Evaluation & Sanity / Robustness Suite
- 200 Held-Out Scenarios (seeds 2000-2199) featuring unseen attacks:
  (collusion, threshold_prober, subtle drift latency-only, reactive margin=0.15)
- Evaluates:
  1. Static Defaults (0.30, 0.60/0.38/0.20)
  2. Best Single Static (grid_a0.20_off+0.20)
  3. PID Controller on alpha
  4. Per-Attack-Type Static (Oracle-informed reference)
  5. Contextual Bandit (10 seeds 42-51)
  6. PPO Discrete (10 seeds 42-51, using VAL-selected checkpoints)
  7. PPO Continuous (10 seeds 42-51, using VAL-selected checkpoints)
  8. Oracle Ceiling (per-scenario best baseline)
- Sanity Runs:
  - Modal Profile Static Controller
  - Random Action Policy
  - Shuffled Observation Policy
- Robustness Scaling:
  - N = 10 nodes
  - N = 50 nodes
- Statistical Rigor:
  - Paired bootstrap 95% CI on Reward difference vs best static
  - Paired bootstrap 95% CI on Attacker Time-Above-Threshold difference vs best static
  - Honest / flaky false quarantine and worst honest node flag rate
  - Profile usage distribution and collapse check (>90% one profile)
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

from rl.train_detector_v3 import PlattCalibrator
import __main__
setattr(__main__, "PlattCalibrator", PlattCalibrator)
if "__mp_main__" in sys.modules:
    setattr(sys.modules["__mp_main__"], "PlattCalibrator", PlattCalibrator)
setattr(sys.modules[__name__], "PlattCalibrator", PlattCalibrator)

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
    ACTION_PROFILES,
)
from rl_v4.baselines import StaticController, PIDController, run_episode
from rl_v4.models import DiscreteActorCritic, ContinuousActorCritic, OBS_DIM, NUM_PROFILES
from rl_v4.train_bandit import LinUCBBandit
from rl_v4.decision_eval import evaluate_restored_criteria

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


def build_heldout_scenarios(threat_model: ThreatModel = ThreatModel.REPUTATION_ONLY, N: int = 20) -> List[ScenarioConfig]:
    """Constructs 200 deterministic HELDOUT scenarios ensuring unseen attack variants."""
    scenarios = []
    for i, seed in enumerate(HELDOUT_SEEDS):
        att_role = HELDOUT_ATTACKS[i % len(HELDOUT_ATTACKS)]
        cfg = build_scenario_config(seed, att_role, threat_model=threat_model, N=N)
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
    if '__mp_main__' in sys.modules:
        sys.modules['__mp_main__'].PlattCalibrator = PlattCalibrator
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
        try:
            agent.load_state_dict(torch.load(ctrl_params["filepath"], map_location="cpu", weights_only=True))
        except Exception:
            agent.load_state_dict(torch.load(ctrl_params["filepath"], map_location="cpu"))
        agent.eval()
        ctrl = PPODiscreteWrapper(agent, name=f"PPO Discrete Seed {ctrl_params.get('seed')}")
    elif ctrl_type == "ppo_continuous":
        agent = ContinuousActorCritic()
        try:
            agent.load_state_dict(torch.load(ctrl_params["filepath"], map_location="cpu", weights_only=True))
        except Exception:
            agent.load_state_dict(torch.load(ctrl_params["filepath"], map_location="cpu"))
        agent.eval()
        ctrl = PPOContinuousWrapper(agent, name=f"PPO Continuous Seed {ctrl_params.get('seed')}")
    elif ctrl_type == "modal":
        ctrl = ModalProfileController(modal_profile_idx=ctrl_params["modal_idx"])
    elif ctrl_type == "random":
        ctrl = RandomPolicyController(seed=ctrl_params.get("seed", 42))
    elif ctrl_type == "shuffled":
        agent = DiscreteActorCritic()
        try:
            agent.load_state_dict(torch.load(ctrl_params["filepath"], map_location="cpu", weights_only=True))
        except Exception:
            agent.load_state_dict(torch.load(ctrl_params["filepath"], map_location="cpu"))
        agent.eval()
        ctrl = ShuffledObservationWrapper(agent, obs_buffer=ctrl_params["obs_buffer"], seed=ctrl_params.get("seed", 42))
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
        self.action_counts = np.zeros(NUM_PROFILES, dtype=np.int64)

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> int:
        act = self.agent.act_inference(obs, deterministic=True)
        if 0 <= act < NUM_PROFILES:
            self.action_counts[act] += 1
        return act


class PPOContinuousWrapper:
    def __init__(self, agent: ContinuousActorCritic, name: str = "PPO Continuous"):
        self.agent = agent
        self.name = name
        self.action_counts = np.zeros(NUM_PROFILES, dtype=np.int64)

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        act = self.agent.act_inference(obs, deterministic=True)
        # Map to closest discrete profile for histogram tracking
        diffs = [abs(act[0] - p["alpha"]) + abs((act[1] - DEFAULT_HEALTHY_T) - p["offset"]) for p in ACTION_PROFILES]
        self.action_counts[int(np.argmin(diffs))] += 1
        return act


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


class ModalProfileController:
    """Static controller locked to a single modal action profile."""
    def __init__(self, modal_profile_idx: int = 0):
        self.modal_profile_idx = modal_profile_idx
        prof = ACTION_PROFILES[modal_profile_idx]
        self.alpha = prof["alpha"]
        self.offset = prof["offset"]
        self.slow_trigger = prof.get("slow_trigger", False)
        self.name = f"Modal Profile (P{modal_profile_idx})"

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> int:
        return self.modal_profile_idx


class RandomPolicyController:
    """Uniform random discrete profile policy."""
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.name = "Random Policy"

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(0, NUM_PROFILES))


class ShuffledObservationWrapper:
    """Policy fed randomly shuffled observations across time to break state contingency."""
    def __init__(self, agent: DiscreteActorCritic, obs_buffer: List[np.ndarray], seed: int = 42):
        self.agent = agent
        self.obs_buffer = obs_buffer
        self.rng = np.random.default_rng(seed)
        self.name = "Shuffled Observations Policy"

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> int:
        shuffled_obs = self.obs_buffer[int(self.rng.integers(0, len(self.obs_buffer)))]
        return self.agent.act_inference(shuffled_obs, deterministic=True)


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
    above_thresh = [r.get("attacker_above_threshold", 0.0) for r in results]
    worst_honest = [r.get("worst_honest_flag_rate", 0.0) for r in results]

    mean_rew, ci_low, ci_high = bootstrap_ci(rewards)
    mean_time, time_low, time_high = bootstrap_ci(above_thresh)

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
            "mean_attacker_above_threshold": float(np.mean([r.get("attacker_above_threshold", 0.0) for r in role_res])),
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
        "mean_attacker_above_threshold": mean_time,
        "ci_above_thresh_95": [time_low, time_high],
        "worst_honest_node_flag_rate": float(max(worst_honest)) if worst_honest else 0.0,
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
    discrete_seeds: List[int] = list(range(42, 52)),
    continuous_seeds: List[int] = list(range(42, 52)),
    bandit_seeds: List[int] = list(range(42, 52)),
    n_scenarios: int = 200,
    save_results: bool = True,
) -> Dict[str, Any]:
    print("=" * 105)
    print("PHASE 3: COMPREHENSIVE EVALUATION ON HELDOUT SCENARIOS (SEEDS 2000-2199)")
    print("=" * 105)

    artifacts_dir = os.path.join(REPO_ROOT, "rl_v4", "artifacts")
    headroom_file = os.path.join(artifacts_dir, "headroom_results.json")
    with open(headroom_file, "r") as f:
        headroom_data = json.load(f)

    # Parse best single static
    best_single_id = headroom_data["best_single_config_id"]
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

    # Load VAL checkpoint selection if available
    val_selection_file = os.path.join(artifacts_dir, "val_checkpoint_selection.json")
    val_selection = {}
    if os.path.exists(val_selection_file):
        with open(val_selection_file, "r") as f:
            val_selection = json.load(f)
        print(f"Loaded VAL checkpoint selections from {val_selection_file}")

    eval_output = {}
    best_discrete_model_path = None
    best_discrete_seed = 42

    for tm in [ThreatModel.REPUTATION_ONLY, ThreatModel.FULL_OBSERVABILITY]:
        tm_name = tm.value
        print(f"\n=======================================================")
        print(f"EVALUATING THREAT MODEL: {tm_name.upper()}")
        print(f"=======================================================")
        scenarios = build_heldout_scenarios(threat_model=tm, N=20)[:n_scenarios]

        tm_results = {}
        all_scenario_rewards = {}  # sid -> {ctrl_name: total_reward}
        all_scenario_times = {}    # sid -> {ctrl_name: attacker_above_threshold}
        for sc in scenarios:
            all_scenario_rewards[sc.scenario_id] = {}
            all_scenario_times[sc.scenario_id] = {}

        # 1. Static Defaults
        print("  Evaluating Static Defaults (alpha=0.30, off=0.00)...")
        def_res = evaluate_controller_parallel("static", {"alpha": 0.30, "offset": 0.0, "name": "Static Defaults"}, scenarios)
        tm_results["static_defaults"] = summarize_evaluation_results(def_res)
        for r in def_res:
            all_scenario_rewards[r["scenario_id"]]["static_defaults"] = r["total_reward"]
            all_scenario_times[r["scenario_id"]]["static_defaults"] = r.get("attacker_above_threshold", 0.0)

        # 2. Best Single Static from Grid
        print(f"  Evaluating Best Single Static ({best_single_id}: alpha={best_alpha:.2f}, off={best_offset:+.2f})...")
        best_res = evaluate_controller_parallel("static", {"alpha": best_alpha, "offset": best_offset, "name": best_single_id}, scenarios)
        tm_results["best_static"] = summarize_evaluation_results(best_res)
        for r in best_res:
            all_scenario_rewards[r["scenario_id"]]["best_static"] = r["total_reward"]
            all_scenario_times[r["scenario_id"]]["best_static"] = r.get("attacker_above_threshold", 0.0)

        # 3. PID Controller
        print("  Evaluating PID Controller on alpha...")
        pid_res = evaluate_controller_parallel("pid", {}, scenarios)
        tm_results["pid_controller"] = summarize_evaluation_results(pid_res)
        for r in pid_res:
            all_scenario_rewards[r["scenario_id"]]["pid"] = r["total_reward"]
            all_scenario_times[r["scenario_id"]]["pid"] = r.get("attacker_above_threshold", 0.0)

        # 4. Per-Attack-Type Static
        print("  Evaluating Per-Attack-Type Static (Oracle-informed reference)...")
        pat_res = evaluate_controller_parallel("per_attack", {"role_configs": role_configs}, scenarios)
        tm_results["per_attack_static"] = summarize_evaluation_results(pat_res)
        for r in pat_res:
            all_scenario_rewards[r["scenario_id"]]["per_attack"] = r["total_reward"]
            all_scenario_times[r["scenario_id"]]["per_attack"] = r.get("attacker_above_threshold", 0.0)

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

        # 6. PPO Discrete (10 seeds)
        ppo_disc_summaries = []
        ppo_disc_per_seed = {}
        for d_seed in discrete_seeds:
            # Check VAL selection first
            sel_entry = val_selection.get("discrete", {}).get(str(d_seed), {}).get("best_checkpoint")
            if sel_entry and os.path.exists(sel_entry["checkpoint_path"]):
                d_path = sel_entry["checkpoint_path"]
            else:
                d_path = os.path.join(artifacts_dir, f"ppo_discrete_seed{d_seed}_final.pt")

            if os.path.exists(d_path):
                d_res = evaluate_controller_parallel("ppo_discrete", {"filepath": d_path, "seed": d_seed}, scenarios)
                s_sum = summarize_evaluation_results(d_res)
                s_sum["seed"] = d_seed
                s_sum["checkpoint_used"] = d_path

                # Track profile usage & collapse from train/val profile usage artifact
                usage_file = os.path.join(artifacts_dir, "profile_usage", f"ppo_discrete_seed{d_seed}_val_profile_usage.json")
                if not os.path.exists(usage_file):
                    usage_file = os.path.join(artifacts_dir, "profile_usage", f"ppo_discrete_seed{d_seed}_train_profile_usage.json")
                if os.path.exists(usage_file):
                    with open(usage_file) as f:
                        u_data = json.load(f)
                    s_sum["collapsed"] = u_data.get("collapsed", False)
                    s_sum["max_profile_fraction"] = u_data.get("max_profile_fraction", 0.0)
                else:
                    s_sum["collapsed"] = False
                    s_sum["max_profile_fraction"] = 0.0

                s_sum["beat_static"] = bool(s_sum["mean_reward"] > tm_results["best_static"]["mean_reward"])
                ppo_disc_summaries.append(s_sum)
                ppo_disc_per_seed[str(d_seed)] = s_sum
                for r in d_res:
                    all_scenario_rewards[r["scenario_id"]][f"ppo_discrete_seed{d_seed}"] = r["total_reward"]
                    all_scenario_times[r["scenario_id"]][f"ppo_discrete_seed{d_seed}"] = r.get("attacker_above_threshold", 0.0)

        if ppo_disc_summaries:
            d_rews = [s["mean_reward"] for s in ppo_disc_summaries]
            d_times = [s["mean_attacker_above_threshold"] for s in ppo_disc_summaries]
            d_hfqs = [s["mean_honest_fq"] for s in ppo_disc_summaries]
            d_ffqs = [s["mean_flaky_fq"] for s in ppo_disc_summaries]
            d_cnts = [s["mean_containment"] for s in ppo_disc_summaries]
            d_worsts = [s["worst_honest_node_flag_rate"] for s in ppo_disc_summaries]

            best_s_idx = int(np.argmax(d_rews))
            worst_s_idx = int(np.argmin(d_rews))
            if tm == ThreatModel.REPUTATION_ONLY:
                best_discrete_seed = ppo_disc_summaries[best_s_idx]["seed"]
                best_discrete_model_path = ppo_disc_summaries[best_s_idx]["checkpoint_used"]

            # Paired Bootstrap Differences
            static_rews = [r["total_reward"] for r in best_res]
            static_times = [r.get("attacker_above_threshold", 0.0) for r in best_res]
            # Mean across evaluated seeds per scenario
            n_evaluated_seeds = len(ppo_disc_summaries)
            mean_seed_rews_per_sc = [
                float(np.mean([all_scenario_rewards[sc.scenario_id][f"ppo_discrete_seed{s['seed']}"] for s in ppo_disc_summaries]))
                for sc in scenarios
            ]
            mean_seed_times_per_sc = [
                float(np.mean([all_scenario_times[sc.scenario_id][f"ppo_discrete_seed{s['seed']}"] for s in ppo_disc_summaries]))
                for sc in scenarios
            ]

            rew_diffs = [p - s for p, s in zip(mean_seed_rews_per_sc, static_rews)]
            mean_rew_diff, r_ci_low, r_ci_high = bootstrap_ci(rew_diffs)

            time_diffs = [s - p for p, s in zip(mean_seed_times_per_sc, static_times)]
            mean_time_diff, t_ci_low, t_ci_high = bootstrap_ci(time_diffs)

            seeds_beat = sum(1 for s in ppo_disc_summaries if s["beat_static"])
            seeds_collapsed = sum(1 for s in ppo_disc_summaries if s["collapsed"])

            tm_results["ppo_discrete"] = {
                "mean_reward": float(np.mean(d_rews)),
                "std_reward": float(np.std(d_rews)),
                "ci_95": [float(np.percentile(d_rews, 2.5)), float(np.percentile(d_rews, 97.5))] if len(d_rews) > 1 else ppo_disc_summaries[0]["ci_95"],
                "mean_attacker_above_threshold": float(np.mean(d_times)),
                "mean_honest_fq": float(np.mean(d_hfqs)),
                "mean_flaky_fq": float(np.mean(d_ffqs)),
                "worst_honest_node_flag_rate": float(max(d_worsts)),
                "mean_containment": float(np.mean(d_cnts)),
                "n_seeds": len(ppo_disc_summaries),
                "best_seed": ppo_disc_summaries[best_s_idx]["seed"],
                "best_seed_reward": float(d_rews[best_s_idx]),
                "worst_seed": ppo_disc_summaries[worst_s_idx]["seed"],
                "worst_seed_reward": float(d_rews[worst_s_idx]),
                "bootstrap_diff_ci": [r_ci_low, r_ci_high],
                "diff_vs_best_static": mean_rew_diff,
                "bootstrap_time_diff_ci": [t_ci_low, t_ci_high],
                "time_diff_vs_best_static": mean_time_diff,
                "seeds_beating_static": seeds_beat,
                "seeds_collapsed": seeds_collapsed,
                "per_seed": ppo_disc_per_seed,
                "by_attack": ppo_disc_summaries[best_s_idx]["by_attack"],
                "collusion_summary": ppo_disc_summaries[best_s_idx]["collusion_summary"],
            }
            print(f"  PPO Discrete ({len(ppo_disc_summaries)} seeds): Mean Reward = {tm_results['ppo_discrete']['mean_reward']:.4f} (Diff: {mean_rew_diff:+.4f}, CI: [{r_ci_low:.4f}, {r_ci_high:.4f}])")
            print(f"    Seeds beating static: {seeds_beat}/{len(ppo_disc_summaries)}, Collapsed: {seeds_collapsed}/{len(ppo_disc_summaries)}")

        # 7. PPO Continuous (10 seeds)
        ppo_cont_summaries = []
        ppo_cont_per_seed = {}
        for c_seed in continuous_seeds:
            sel_entry = val_selection.get("continuous", {}).get(str(c_seed), {}).get("best_checkpoint")
            if sel_entry and os.path.exists(sel_entry["checkpoint_path"]):
                c_path = sel_entry["checkpoint_path"]
            else:
                c_path = os.path.join(artifacts_dir, f"ppo_continuous_seed{c_seed}_final.pt")

            if os.path.exists(c_path):
                c_res = evaluate_controller_parallel("ppo_continuous", {"filepath": c_path, "seed": c_seed}, scenarios)
                s_sum = summarize_evaluation_results(c_res)
                s_sum["seed"] = c_seed
                s_sum["checkpoint_used"] = c_path

                usage_file = os.path.join(artifacts_dir, "profile_usage", f"ppo_continuous_seed{c_seed}_val_profile_usage.json")
                if not os.path.exists(usage_file):
                    usage_file = os.path.join(artifacts_dir, "profile_usage", f"ppo_continuous_seed{c_seed}_train_profile_usage.json")
                if os.path.exists(usage_file):
                    with open(usage_file) as f:
                        u_data = json.load(f)
                    s_sum["collapsed"] = u_data.get("collapsed", False)
                    s_sum["max_profile_fraction"] = u_data.get("max_profile_fraction", 0.0)
                else:
                    s_sum["collapsed"] = False
                    s_sum["max_profile_fraction"] = 0.0

                s_sum["beat_static"] = bool(s_sum["mean_reward"] > tm_results["best_static"]["mean_reward"])
                ppo_cont_summaries.append(s_sum)
                ppo_cont_per_seed[str(c_seed)] = s_sum
                for r in c_res:
                    all_scenario_rewards[r["scenario_id"]][f"ppo_continuous_seed{c_seed}"] = r["total_reward"]

        if ppo_cont_summaries:
            c_rews = [s["mean_reward"] for s in ppo_cont_summaries]
            c_times = [s["mean_attacker_above_threshold"] for s in ppo_cont_summaries]
            c_hfqs = [s["mean_honest_fq"] for s in ppo_cont_summaries]
            c_cnts = [s["mean_containment"] for s in ppo_cont_summaries]
            c_worsts = [s["worst_honest_node_flag_rate"] for s in ppo_cont_summaries]

            tm_results["ppo_continuous"] = {
                "mean_reward": float(np.mean(c_rews)),
                "std_reward": float(np.std(c_rews)),
                "ci_95": [float(np.percentile(c_rews, 2.5)), float(np.percentile(c_rews, 97.5))] if len(c_rews) > 1 else ppo_cont_summaries[0]["ci_95"],
                "mean_attacker_above_threshold": float(np.mean(c_times)),
                "mean_honest_fq": float(np.mean(c_hfqs)),
                "worst_honest_node_flag_rate": float(max(c_worsts)),
                "mean_containment": float(np.mean(c_cnts)),
                "n_seeds": len(ppo_cont_summaries),
                "per_seed": ppo_cont_per_seed,
            }
            print(f"  PPO Continuous ({len(ppo_cont_summaries)} seeds): Mean Reward = {tm_results['ppo_continuous']['mean_reward']:.4f}")

        # 8. Oracle Ceiling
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

    # 9. Sanity Runs (Evaluated on REPUTATION_ONLY)
    print("\n=======================================================")
    print("EVALUATING SANITY POLICIES (Modal, Random, Shuffled)")
    print("=======================================================")
    main_scenarios = build_heldout_scenarios(threat_model=ThreatModel.REPUTATION_ONLY, N=20)[:n_scenarios]

    # Find modal profile of best PPO discrete seed
    modal_idx = 0
    if best_discrete_seed is not None:
        usage_file = os.path.join(artifacts_dir, "profile_usage", f"ppo_discrete_seed{best_discrete_seed}_val_profile_usage.json")
        if not os.path.exists(usage_file):
            usage_file = os.path.join(artifacts_dir, "profile_usage", f"ppo_discrete_seed{best_discrete_seed}_train_profile_usage.json")
        if os.path.exists(usage_file):
            with open(usage_file) as f:
                u_d = json.load(f)
            counts = u_d.get("profile_counts", [])
            if counts:
                modal_idx = int(np.argmax(counts))

    print(f"  Sanity 1: Modal Profile (Index {modal_idx})...")
    modal_res = evaluate_controller_parallel("modal", {"modal_idx": modal_idx}, main_scenarios)
    modal_summary = summarize_evaluation_results(modal_res)

    print("  Sanity 2: Uniform Random Policy...")
    random_res = evaluate_controller_parallel("random", {"seed": 42}, main_scenarios)
    random_summary = summarize_evaluation_results(random_res)

    print("  Sanity 3: Shuffled Observations Policy...")
    # Build dummy observation buffer
    dummy_env = DecenWatchEnvV4()
    obs_buffer = []
    for sc in main_scenarios[:20]:
        o, _ = dummy_env.reset(sc)
        obs_buffer.append(o)
        for _ in range(5):
            o, _, t, tr, _ = dummy_env.step(0)
            obs_buffer.append(o)
            if t or tr: break

    target_model_path = best_discrete_model_path or os.path.join(artifacts_dir, "ppo_discrete_seed42_final.pt")
    shuffled_res = evaluate_controller_parallel("shuffled", {"filepath": target_model_path, "obs_buffer": obs_buffer, "seed": 42}, main_scenarios)
    shuffled_summary = summarize_evaluation_results(shuffled_res)

    sanity_runs = {
        "modal_profile": {
            "modal_index": modal_idx,
            "mean_reward": modal_summary["mean_reward"],
            "ci_95": modal_summary["ci_95"],
            "mean_containment": modal_summary["mean_containment"],
        },
        "random_policy": {
            "mean_reward": random_summary["mean_reward"],
            "ci_95": random_summary["ci_95"],
            "mean_containment": random_summary["mean_containment"],
        },
        "shuffled_observations": {
            "mean_reward": shuffled_summary["mean_reward"],
            "ci_95": shuffled_summary["ci_95"],
            "mean_containment": shuffled_summary["mean_containment"],
        },
    }
    print(f"  Sanity Rewards -> Modal: {modal_summary['mean_reward']:.4f}, Random: {random_summary['mean_reward']:.4f}, Shuffled: {shuffled_summary['mean_reward']:.4f}")

    # 10. Robustness: Cluster Sizes N=10 and N=50
    print("\n=======================================================")
    print("EVALUATING ROBUSTNESS ACROSS SCALES (N=10, N=50)")
    print("=======================================================")
    robustness_data = {}
    for test_N in [10, 50]:
        print(f"  Evaluating at scale N={test_N} nodes...")
        scale_scenarios = build_heldout_scenarios(threat_model=ThreatModel.REPUTATION_ONLY, N=test_N)[:n_scenarios]
        scale_static = evaluate_controller_parallel("static", {"alpha": best_alpha, "offset": best_offset, "name": f"Static_N{test_N}"}, scale_scenarios)
        scale_ppo = evaluate_controller_parallel("ppo_discrete", {"filepath": target_model_path, "seed": best_discrete_seed}, scale_scenarios)

        sum_static = summarize_evaluation_results(scale_static)
        sum_ppo = summarize_evaluation_results(scale_ppo)
        robustness_data[f"N{test_N}"] = {
            "static_mean_reward": sum_static["mean_reward"],
            "ppo_mean_reward": sum_ppo["mean_reward"],
            "static_containment": sum_static["mean_containment"],
            "ppo_containment": sum_ppo["mean_containment"],
            "static_honest_fq": sum_static["mean_honest_fq"],
            "ppo_honest_fq": sum_ppo["mean_honest_fq"],
        }
        print(f"    N={test_N} -> Best Static: {sum_static['mean_reward']:.4f} | PPO Discrete: {sum_ppo['mean_reward']:.4f}")

    # Assembly
    output_payload = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_heldout_scenarios": n_scenarios,
        "main_threat_model": eval_output["reputation_only"],
        "stress_threat_model": eval_output["full_observability"],
        "sanity_runs": sanity_runs,
        "robustness": robustness_data,
    }

    if save_results:
        eval_file = os.path.join(artifacts_dir, "evaluation_results.json")
        with open(eval_file, "w") as f:
            json.dump(output_payload, f, indent=2)
        print(f"\nSaved comprehensive evaluation results to {eval_file}")

        # Automatically execute Phase 4 decision evaluation
        dec_file = os.path.join(REPO_ROOT, "rl_v4", "DECISION.md")
        evaluate_restored_criteria(eval_file, dec_file)
        print(f"Updated restored Phase 4 decision in {dec_file}")

    return output_payload


if __name__ == "__main__":
    run_full_heldout_evaluation()
