"""
rl_v4/train_bandit.py

Linear Contextual Bandit Baseline (LinUCB) on the 16 Discrete Action Profiles:
- Uses disjoint linear models per arm (action profile)
- Context is the 30-dim robust label-free state vector
- Bounded ridge regression updates per epoch
- Evaluates across TRAIN seeds 1000-1499 for 10 seeds (42-51)
"""

import os
import sys
import json
import time
import pickle
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl_v4.env_closed import (
    DecenWatchEnvV4,
    ScenarioConfig,
    build_scenario_config,
    ThreatModel,
    ACTION_PROFILES,
)

OBS_DIM = 30
NUM_ARMS = len(ACTION_PROFILES)  # 16


class LinUCBBandit:
    """Disjoint LinUCB Contextual Bandit for 16 action profiles."""
    def __init__(self, obs_dim: int = OBS_DIM, num_arms: int = NUM_ARMS, alpha_ucb: float = 0.5, l2_reg: float = 1.0):
        self.obs_dim = obs_dim
        self.num_arms = num_arms
        self.alpha_ucb = alpha_ucb
        self.l2_reg = l2_reg

        # A_a = d x d matrix, b_a = d vector for each arm
        self.A = [np.eye(obs_dim, dtype=np.float64) * l2_reg for _ in range(num_arms)]
        self.b = [np.zeros((obs_dim, 1), dtype=np.float64) for _ in range(num_arms)]
        self.inv_A = [np.eye(obs_dim, dtype=np.float64) / l2_reg for _ in range(num_arms)]

    def select_action(self, obs: np.ndarray, explore: bool = True) -> int:
        x = np.asarray(obs, dtype=np.float64).reshape(-1, 1)
        # Normalize context vector to unit norm if non-zero
        norm_x = np.linalg.norm(x)
        if norm_x > 1e-6:
            x_norm = x / norm_x
        else:
            x_norm = x

        p = np.zeros(self.num_arms)
        for a in range(self.num_arms):
            theta_a = self.inv_A[a] @ self.b[a]
            mean_est = float((theta_a.T @ x_norm).item())
            if explore:
                uncertainty = self.alpha_ucb * float(np.sqrt(max(0.0, (x_norm.T @ self.inv_A[a] @ x_norm).item())))
                p[a] = mean_est + uncertainty
            else:
                p[a] = mean_est

        return int(np.argmax(p))

    def update(self, action: int, obs: np.ndarray, reward: float):
        x = np.asarray(obs, dtype=np.float64).reshape(-1, 1)
        norm_x = np.linalg.norm(x)
        if norm_x > 1e-6:
            x_norm = x / norm_x
        else:
            x_norm = x

        a = action
        self.A[a] += x_norm @ x_norm.T
        self.b[a] += reward * x_norm
        # Efficient Sherman-Morrison update for inverse
        inv_A = self.inv_A[a]
        numerator = inv_A @ x_norm @ x_norm.T @ inv_A
        denominator = 1.0 + float((x_norm.T @ inv_A @ x_norm).item())
        self.inv_A[a] = inv_A - numerator / denominator

    def save(self, filepath: str):
        payload = {
            "A": [a.tolist() for a in self.A],
            "b": [b.tolist() for b in self.b],
            "inv_A": [inv.tolist() for inv in self.inv_A],
            "alpha_ucb": self.alpha_ucb,
            "l2_reg": self.l2_reg,
        }
        with open(filepath, "w") as f:
            json.dump(payload, f)

    def load(self, filepath: str):
        with open(filepath, "r") as f:
            payload = json.load(f)
        self.A = [np.array(a, dtype=np.float64) for a in payload["A"]]
        self.b = [np.array(b, dtype=np.float64) for b in payload["b"]]
        self.inv_A = [np.array(inv, dtype=np.float64) for inv in payload["inv_A"]]
        self.alpha_ucb = payload["alpha_ucb"]
        self.l2_reg = payload["l2_reg"]


def train_bandit_single_run(
    seed: int,
    total_steps: int = 50000,
    save_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Trains a contextual bandit on TRAIN scenarios (seeds 1000-1499)."""
    env = DecenWatchEnvV4(discrete_actions=True)
    bandit = LinUCBBandit(alpha_ucb=0.5)

    train_attacks = ["blatant", "flapping", "periodic_onoff", "reactive", "slow_poison", "subtle_drift", "flaky_only", "honest_only"]
    rng = np.random.default_rng(seed)

    steps = 0
    episodes = 0
    history = []

    while steps < total_steps:
        # Sample training seed and attack
        ep_seed = int(rng.integers(1000, 1500))
        att_role = rng.choice(train_attacks)
        sc = build_scenario_config(ep_seed, att_role, ThreatModel.REPUTATION_ONLY)

        obs, _ = env.reset(sc)
        ep_reward = 0.0
        ep_containment = []
        ep_honest_fq = []
        ep_flaky_fq = []

        terminated = False
        while not terminated and steps < total_steps:
            action = bandit.select_action(obs, explore=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            bandit.update(action, obs, reward)

            obs = next_obs
            steps += 1
            ep_reward += reward
            ep_containment.append(info["containment"])
            ep_honest_fq.append(info["honest_false_quar"])
            ep_flaky_fq.append(info["flaky_false_quar"])

        episodes += 1
        history.append({
            "episode": episodes,
            "step": steps,
            "total_reward": ep_reward,
            "containment": float(np.mean(ep_containment)),
            "honest_fq": float(np.mean(ep_honest_fq)),
            "flaky_fq": float(np.mean(ep_flaky_fq)),
        })

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        bandit.save(os.path.join(save_dir, f"bandit_seed{seed}.json"))

    return {
        "seed": seed,
        "total_steps": steps,
        "episodes": episodes,
        "final_mean_reward": float(np.mean([h["total_reward"] for h in history[-50:]])),
        "bandit": bandit,
    }


def _train_bandit_worker(args) -> Dict[str, Any]:
    seed, total_steps, save_dir = args
    import sys
    from rl.train_detector_v3 import PlattCalibrator
    sys.modules['__main__'].PlattCalibrator = PlattCalibrator
    return train_bandit_single_run(seed=seed, total_steps=total_steps, save_dir=save_dir)


def train_all_bandit_seeds(
    seeds: List[int] = list(range(42, 52)),
    total_steps: int = 50000,
    save_dir: Optional[str] = None,
    n_workers: int = 10,
) -> List[Dict[str, Any]]:
    """Trains Contextual Bandit models across all 10 seeds in parallel."""
    if save_dir is None:
        save_dir = os.path.join(REPO_ROOT, "rl_v4", "artifacts", "bandit")
    os.makedirs(save_dir, exist_ok=True)

    print(f"Training Contextual Bandit across {len(seeds)} seeds ({seeds}) for {total_steps} steps each...")
    import multiprocessing as mp
    tasks = [(s, total_steps, save_dir) for s in seeds]
    with mp.Pool(processes=min(n_workers, len(seeds))) as pool:
        results = pool.map(_train_bandit_worker, tasks)

    print("Bandit training across all seeds complete!")
    return results


if __name__ == "__main__":
    train_all_bandit_seeds()
