"""
rl_v4/baselines.py

Baseline Controllers for DecenWatch Closed-Loop Evaluation:
1. Static Defaults (alpha=0.30, thresholds=[0.60, 0.38, 0.20])
2. Static Grid Search (over alpha in {0.1, 0.2, 0.3, 0.5} x offset in {-0.10..+0.20 step 0.05})
3. Best Constant Profile (from discrete action profiles)
4. PID Controller on alpha (dynamic tracking error on fleet reputation)
5. Per-Attack-Type Static (oracle-informed upper reference using scenario labels)
6. Oracle Controller (time-varying / per-scenario ceiling whose search space includes every baseline)
"""

import os
import sys
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_v4.env_closed import (
    DEFAULT_ALPHA,
    DEFAULT_HEALTHY_T,
    DEFAULT_SUSPICIOUS_T,
    DEFAULT_FAULTY_T,
    ACTION_PROFILES,
    ScenarioConfig,
    DecenWatchEnvV4,
)

# 28 Static Grid Combinations
GRID_ALPHAS = [0.1, 0.2, 0.3, 0.5]
GRID_OFFSETS = [-0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20]


class StaticController:
    """Fixed static alpha and threshold offset."""
    def __init__(self, alpha: float = DEFAULT_ALPHA, offset: float = 0.0, slow_trigger: bool = False, name: str = "Static"):
        self.alpha = float(alpha)
        self.offset = float(offset)
        self.slow_trigger = bool(slow_trigger)
        self.name = name

    def reset(self):
        pass

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "offset": self.offset,
            "slow_trigger": self.slow_trigger,
        }


class PIDController:
    """PID controller dynamically adapting alpha based on fleet reputation error."""
    def __init__(self, target_rep: float = 0.90, Kp: float = 0.40, Ki: float = 0.05, Kd: float = 0.10, offset: float = 0.0):
        self.target_rep = target_rep
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.offset = offset
        self.alpha = DEFAULT_ALPHA
        self.slow_trigger = False
        self.integral_error = 0.0
        self.prev_error = 0.0
        self.name = "PID on alpha"

    def reset(self):
        self.integral_error = 0.0
        self.prev_error = 0.0

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        # Obs[9] is median EWMA quantile (index 9 in 30-dim vector)
        med_ewma = float(obs[9]) if len(obs) > 9 else 0.90
        error = self.target_rep - med_ewma

        self.integral_error = float(np.clip(self.integral_error + error, -2.0, 2.0))
        derivative = float(error - self.prev_error)
        self.prev_error = float(error)

        delta_alpha = self.Kp * error + self.Ki * self.integral_error + self.Kd * derivative
        alpha = float(np.clip(DEFAULT_ALPHA + delta_alpha, 0.05, 0.50))
        return {
            "alpha": alpha,
            "offset": self.offset,
            "slow_trigger": False,
        }


def run_episode(
    env: DecenWatchEnvV4,
    scenario_cfg: ScenarioConfig,
    controller_fn,
) -> Dict[str, Any]:
    """Runs a full 60-epoch closed-loop episode and collects complete trajectory metrics."""
    init_alpha = getattr(controller_fn, "alpha", DEFAULT_ALPHA)
    init_offset = getattr(controller_fn, "offset", 0.0)
    init_slow = getattr(controller_fn, "slow_trigger", False)
    obs, info = env.reset(
        scenario_cfg,
        initial_alpha=init_alpha,
        initial_offset=init_offset,
        initial_slow_trigger=init_slow,
    )
    if hasattr(controller_fn, "reset"):
        controller_fn.reset()

    rewards = []
    r_containments = []
    r_honest_fqs = []
    r_flaky_fqs = []
    r_action_deltas = []
    containments = []
    honest_fq = []
    flaky_fq = []
    churns = []
    above_thresh = []
    alphas = []
    t_faultys = []
    honest_quar_counts = {nid: 0 for nid, st in env.nodes.items() if not (st.is_malicious or st.is_flaky)}

    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = controller_fn(obs) if callable(controller_fn) else controller_fn.get_action(obs)
        obs, reward, terminated, truncated, step_info = env.step(action)

        rewards.append(reward)
        r_containments.append(step_info["r_containment"])
        r_honest_fqs.append(step_info["r_honest_fq"])
        r_flaky_fqs.append(step_info["r_flaky_fq"])
        r_action_deltas.append(step_info["r_action_delta"])
        containments.append(step_info["containment"])
        honest_fq.append(step_info["honest_false_quar"])
        flaky_fq.append(step_info["flaky_false_quar"])
        churns.append(step_info["tier_churn"])
        above_thresh.append(step_info["attacker_above_threshold"])
        alphas.append(step_info["alpha"])
        t_faultys.append(step_info["T_F"])

        for nid in honest_quar_counts:
            if nid in env.nodes and env.nodes[nid].tier in (2, 3):
                honest_quar_counts[nid] += 1

    total_reward = float(np.sum(rewards))
    mean_containment = float(np.mean(containments))
    mean_honest_fq = float(np.mean(honest_fq))
    mean_flaky_fq = float(np.mean(flaky_fq))
    mean_churn = float(np.mean(churns))
    mean_above_thresh = float(np.mean(above_thresh))
    worst_honest_flag_rate = float(max(honest_quar_counts.values()) / 60.0) if honest_quar_counts else 0.0

    # Detection delay: first epoch where containment > 0.5 (or max 60)
    delay = 60.0
    for ep_idx, c in enumerate(containments):
        if c >= 0.50:
            delay = float(ep_idx + 1)
            break

    return {
        "scenario_id": scenario_cfg.scenario_id,
        "attacker_role": scenario_cfg.attacker_role,
        "seed": scenario_cfg.seed,
        "total_reward": total_reward,
        "reward_containment": float(np.sum(r_containments)),
        "reward_honest_fq": float(np.sum(r_honest_fqs)),
        "reward_flaky_fq": float(np.sum(r_flaky_fqs)),
        "reward_action_delta": float(np.sum(r_action_deltas)),
        "containment": mean_containment,
        "honest_false_quar": mean_honest_fq,
        "flaky_false_quar": mean_flaky_fq,
        "worst_honest_flag_rate": worst_honest_flag_rate,
        "tier_churn": mean_churn,
        "attacker_above_threshold": mean_above_thresh,
        "detection_delay": delay,
        "mean_alpha": float(np.mean(alphas)),
        "mean_T_F": float(np.mean(t_faultys)),
    }
