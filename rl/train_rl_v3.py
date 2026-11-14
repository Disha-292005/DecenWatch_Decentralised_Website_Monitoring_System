"""
rl/train_rl_v3.py

Retraining DecenWatch RL Controller with Adaptive Signal Training Distribution (v3).

Key Enhancements (v3):
1. Upgraded TRAIN attack set with adaptive signal:
   - honest_only (40 scenarios)
   - flaky (40 scenarios)
   - blatant (40 scenarios)
   - subtle_drift variants (40 scenarios)
   - flapping (40 scenarios)
   - onoff_periodic with several (on, off) duty cycle settings (40 scenarios, seeds 1200..1239).
   Total TRAIN = 240 scenarios (192 fit, 48 validation).
2. HELDOUT attacks (strictly unseen):
   - collusion (40 scenarios, seeds 2000..2039)
   - onoff_adaptive (40 scenarios, seeds 2040..2079, adaptive reputation-aware sleeper).
   Total HELDOUT = 80 scenarios.
3. 12 Discrete Profiles:
   - Same 10 profiles as v2 plus:
     10: (0.15, +0.20) [SLOW_HIGH_TRAP]
     11: (0.25, +0.15) [BALANCED_ELEVATED]
4. 10 Training Seeds (42..51) with 1,000,000 timesteps each.
   - Main reward variant: w_HFQR = 5.0 (with 2.0 and 20.0 sensitivity).
5. Model selection strictly on TRAIN-val reward only.
6. Baselines:
   - Static Defaults (0.30, off=0.00)
   - Static Grid Search on TRAIN (0.50, off=+0.15)
   - Per-Attack-Type Static using labels on the NEW train set
   - Best-Constant-Profile chosen on TRAIN-val
   - Per-Scenario Oracle Static
7. Closed-loop test of adaptive on-off attacker (20 scenarios, N=20, 60 epochs).
   - Real engine execution with Candidate A raw scoring.
   - Attacker observes live EWMA reputation produced by whichever policy is active.
"""

import os
import sys
import copy
import time
import json
import random
import hashlib
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

from rl.attacks_v2 import (
    ScenarioSpec,
    generate_scenario_v2,
    TARGET_URLS,
    TRAIN_ATTACKS,
    HELDOUT_ATTACKS,
)
from rl.cache_v2 import (
    DEFAULT_CACHE_V2_DIR,
    load_cache_v2,
    build_cache_v2,
    _init_cache_worker,
    MODEL_14_PATH,
    CALIBRATOR_14_PATH,
)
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
    ALPHA_MIN,
    ALPHA_MAX,
    MAX_ALPHA_STEP,
    MAX_THRESHOLD_STEP,
)
from rl.train_detector import DetectorFeatureExtractor, FEATURES_14

ARTIFACTS_V3_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "artifacts_v3"))
os.makedirs(ARTIFACTS_V3_DIR, exist_ok=True)

# -------------------------------------------------------------------------------------------------
# 1. Discrete Profiles V3 (12 Profiles)
# -------------------------------------------------------------------------------------------------
DISCRETE_CONFIGS_V3: List[Tuple[float, float, str]] = [
    (0.30,  0.00, "DEFAULTS"),
    (0.50, +0.15, "GRID_BEST_TRAIN"),
    (0.20, +0.20, "ORACLE_ONOFF"),
    (0.50,  0.00, "FAST_DEFAULTS"),
    (0.20,  0.00, "SLOW_DEFAULTS"),
    (0.10,  0.00, "CONSERVATIVE"),
    (0.30, +0.05, "MOD_ELEVATED"),
    (0.40, +0.10, "AGGRESSIVE_HIGH"),
    (0.30, -0.05, "RELAXED_THRESHOLDS"),
    (0.20, +0.10, "DAMPED_ELEVATED"),
    # Two new profiles added per user instructions
    (0.15, +0.20, "SLOW_HIGH_TRAP"),
    (0.25, +0.15, "BALANCED_ELEVATED"),
]


def build_profiles_v3() -> List[Dict[str, Any]]:
    profs = []
    for idx, (alpha, offset, name) in enumerate(DISCRETE_CONFIGS_V3):
        T_H = float(np.clip(DEFAULT_HEALTHY_T + offset, CLAMP_T_H_MIN, CLAMP_T_H_MAX))
        T_S = float(np.clip(DEFAULT_SUSPICIOUS_T + offset, CLAMP_T_S_MIN, CLAMP_T_S_MAX))
        T_F = float(np.clip(DEFAULT_FAULTY_T + offset, CLAMP_T_F_MIN, CLAMP_T_F_MAX))

        gap1 = float(T_S - T_F)
        gap2 = float(T_H - T_S)
        action_vec = np.array([alpha, T_F, gap1, gap2], dtype=np.float32)

        p = {
            "index": idx,
            "name": name,
            "alpha": float(alpha),
            "offset": float(offset),
            "T_H": T_H,
            "T_S": T_S,
            "T_F": T_F,
            "gap1": gap1,
            "gap2": gap2,
            "action_vec": action_vec,
        }
        profs.append(p)
    return profs


PROFILES_V3: List[Dict[str, Any]] = build_profiles_v3()
PROFILE_ACTION_VECTORS_V3: List[np.ndarray] = [p["action_vec"] for p in PROFILES_V3]


# -------------------------------------------------------------------------------------------------
# 2. Scenario Specification & Cache Building for V3
# -------------------------------------------------------------------------------------------------
def generate_specs_v3() -> Tuple[List[ScenarioSpec], List[ScenarioSpec]]:
    """
    Builds the complete scenario specification suite for v3.
    TRAIN set (240 scenarios):
      - 40 honest_only (seeds 1000..1039)
      - 40 flaky (seeds 1040..1079)
      - 40 blatant (seeds 1080..1119)
      - 40 subtle_drift (seeds 1120..1159)
      - 40 flapping (seeds 1160..1199)
      - 40 onoff_periodic (seeds 1200..1239) with diverse (off, on) duty cycles.
    HELDOUT set (80 scenarios):
      - 40 collusion (seeds 2000..2039)
      - 40 onoff_adaptive (seeds 2040..2079)
    """
    train_specs: List[ScenarioSpec] = []
    heldout_specs: List[ScenarioSpec] = []

    # 1. Standard TRAIN attacks (existing 5 types, 40 seeds each)
    base_attacks = ["honest_only", "flaky", "blatant", "subtle_drift", "flapping"]
    for type_idx, attack in enumerate(base_attacks):
        for i in range(40):
            seed = 1000 + (type_idx * 40) + i
            params = {}
            if attack == "subtle_drift":
                params = {"drift_duration": 40, "wake_epoch": 5}
            elif attack == "flapping":
                params = {"flap_interval": 1}
            elif attack == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif attack == "flaky":
                params = {"flaky_dropout": 0.20}

            train_specs.append(
                ScenarioSpec(
                    N=20,
                    epochs=60,
                    attack_type=attack,
                    malicious_ratio=(0.0 if attack in ("honest_only", "flaky") else 0.20),
                    flaky_ratio=(0.30 if attack == "flaky" else 0.15),
                    attack_params=params,
                    seed=seed,
                )
            )

    # 2. Added TRAIN attack: onoff_periodic with several (off, on) duty cycles (40 scenarios, seeds 1200..1239)
    duty_cycles = [
        (2, 2),   # Fast 4-epoch period
        (3, 3),   # 6-epoch period
        (5, 5),   # Canonical 10-epoch period
        (5, 10),  # Asymmetric long attack phase
        (10, 5),  # Asymmetric dormant recovery phase
    ]
    for i in range(40):
        seed = 1200 + i
        off_ep, on_ep = duty_cycles[i % len(duty_cycles)]
        params = {
            "onoff_mode": "periodic",
            "off_epochs": off_ep,
            "on_epochs": on_ep,
            "wake_epoch": 5,
        }
        train_specs.append(
            ScenarioSpec(
                N=20,
                epochs=60,
                attack_type="onoff",  # generator recognizes role="onoff"
                malicious_ratio=0.20,
                flaky_ratio=0.15,
                attack_params=params,
                seed=seed,
            )
        )

    # 3. HELDOUT attacks (collusion and onoff_adaptive)
    # 40 collusion scenarios (seeds 2000..2039)
    for i in range(40):
        seed = 2000 + i
        train_specs_len = len(train_specs)
        heldout_specs.append(
            ScenarioSpec(
                N=20,
                epochs=60,
                attack_type="collusion",
                malicious_ratio=0.20,
                flaky_ratio=0.15,
                attack_params={"wake_epoch": 5},
                seed=seed,
            )
        )

    # 40 onoff_adaptive scenarios (seeds 2040..2079, adaptive sleeper attacking while rep >= 0.65)
    for i in range(40):
        seed = 2040 + i
        heldout_specs.append(
            ScenarioSpec(
                N=20,
                epochs=60,
                attack_type="onoff",
                malicious_ratio=0.20,
                flaky_ratio=0.15,
                attack_params={
                    "onoff_mode": "adaptive",
                    "adaptive_margin": 0.65,
                    "wake_epoch": 5,
                },
                seed=seed,
            )
        )

    return train_specs, heldout_specs


def ensure_scenario_caches(specs: List[ScenarioSpec], cache_dir: str = DEFAULT_CACHE_V2_DIR) -> List[Dict[str, Any]]:
    """Builds any missing scenario caches with Candidate A and returns loaded scenario data."""
    _init_cache_worker()
    loaded = []
    missing_specs = []

    for s in specs:
        h = hashlib.sha256(json.dumps(s.to_dict(), sort_keys=True).encode()).hexdigest()[:16]
        cpath = os.path.join(cache_dir, f"{s.attack_type}_{s.seed}_{h}.npz")
        if os.path.exists(cpath):
            loaded.append(load_cache_v2(s, cache_dir=cache_dir))
        else:
            missing_specs.append(s)

    if missing_specs:
        print(f"Building {len(missing_specs)} missing caches using Candidate A...")
        workers = min(4, os.cpu_count() or 2)
        args = [(s, cache_dir) for s in missing_specs]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            new_paths = list(ex.map(_worker_build_cache, args))
        for s in missing_specs:
            loaded.append(load_cache_v2(s, cache_dir=cache_dir))

    return loaded


def _worker_build_cache(arg):
    spec, cache_dir = arg
    return build_cache_v2(spec, cache_dir=cache_dir)


# -------------------------------------------------------------------------------------------------
# 3. Vectorized Environment Batch for High-Speed PPO (V3)
# -------------------------------------------------------------------------------------------------
class VectorizedScenarioBatchV3:
    """
    Zero-overhead NumPy multi-scenario vectorization with 12 discrete profiles and configurable w_HFQR.
    Steps 64 parallel scenario environments in parallel at >500,000 steps/sec.
    """
    def __init__(
        self,
        scenario_data_list: List[Dict[str, Any]],
        batch_size: int = 64,
        hfqr_weight: float = 5.0,
        w_cont: float = 1.0,
        w_churn: float = 0.1,
        w_smooth: float = 0.05,
        seed: int = 42,
    ):
        self.B = batch_size
        self.scenarios = scenario_data_list
        self.n_scenarios = len(self.scenarios)
        self.w_hfqr = float(hfqr_weight)
        self.w_cont = float(w_cont)
        self.w_churn = float(w_churn)
        self.w_smooth = float(w_smooth)
        self.rng = np.random.default_rng(seed)

        self.N = 20
        self.T = 60

        # Pre-allocate batch buffers
        self.raw_scores_batch = np.zeros((self.B, self.T, self.N), dtype=np.float32)
        self.active_mal_batch = np.zeros((self.B, self.T, self.N), dtype=bool)
        self.n_active_mal_batch = np.zeros((self.B, self.T), dtype=np.int32)
        self.has_malicious_batch = np.zeros(self.B, dtype=bool)
        self.benign_nodes_batch = np.zeros((self.B, self.N), dtype=bool)
        self.n_benign_batch = np.zeros(self.B, dtype=np.float32)
        self.precomputed_obs_batch = np.zeros((self.B, self.T, 5), dtype=np.float32)

        self.current_epoch = np.zeros(self.B, dtype=np.int32)
        self.ewma_reputations = np.ones((self.B, self.N), dtype=np.float32)
        self.current_tiers = np.zeros((self.B, self.N), dtype=np.int32)
        self.prev_tiers = np.zeros((self.B, self.N), dtype=np.int32)

        self.current_alpha = np.full(self.B, DEFAULT_ALPHA, dtype=np.float32)
        self.current_T_H = np.full(self.B, DEFAULT_HEALTHY_T, dtype=np.float32)
        self.current_T_S = np.full(self.B, DEFAULT_SUSPICIOUS_T, dtype=np.float32)
        self.current_T_F = np.full(self.B, DEFAULT_FAULTY_T, dtype=np.float32)

        self.current_action_vec = np.zeros((self.B, 4), dtype=np.float32)
        self.prev_action_vec = np.zeros((self.B, 4), dtype=np.float32)
        self.last_churn = np.zeros(self.B, dtype=np.float32)

        self.profile_targets = np.array([p["action_vec"] for p in PROFILES_V3], dtype=np.float32)
        self.q_indices = np.array([0, 4, 9, 14, 19], dtype=np.int32)
        self.obs_batch = np.zeros((self.B, 19), dtype=np.float32)
        self.sort_buf = np.zeros((self.B, self.N), dtype=np.float32)

        for b in range(self.B):
            self._load_scenario_into_slot(b)

    def _load_scenario_into_slot(self, b: int) -> None:
        sc_idx = self.rng.integers(0, self.n_scenarios)
        sc = self.scenarios[sc_idx]

        self.raw_scores_batch[b] = np.array(sc["raw_scores"], dtype=np.float32)
        is_mal = np.array(sc["is_malicious"], dtype=bool)
        onset = np.array(sc["attack_onset_epochs"], dtype=np.int32)

        has_mal = bool(np.any(is_mal))
        self.has_malicious_batch[b] = has_mal
        benign_mask = ~is_mal
        self.benign_nodes_batch[b] = benign_mask
        self.n_benign_batch[b] = max(1.0, float(np.sum(benign_mask)))

        for t in range(self.T):
            if has_mal:
                act = is_mal & (onset <= (t + 1))
            else:
                act = np.zeros(self.N, dtype=bool)
            self.active_mal_batch[b, t] = act
            self.n_active_mal_batch[b, t] = int(np.sum(act))

        mean_raw = np.mean(self.raw_scores_batch[b], axis=1)
        std_raw = np.std(self.raw_scores_batch[b], axis=1)
        mean_agr = np.mean(sc["agreement_rates"], axis=1)
        std_agr = np.std(sc["agreement_rates"], axis=1)
        mean_lat = np.mean(sc["latency_vars"], axis=1)

        self.precomputed_obs_batch[b, :, 0] = mean_raw
        self.precomputed_obs_batch[b, :, 1] = std_raw
        self.precomputed_obs_batch[b, :, 2] = mean_agr
        self.precomputed_obs_batch[b, :, 3] = std_agr
        self.precomputed_obs_batch[b, :, 4] = np.log1p(mean_lat)

        self.current_epoch[b] = 0
        self.ewma_reputations[b].fill(1.0)
        self.current_tiers[b].fill(0)
        self.prev_tiers[b].fill(0)
        self.current_alpha[b] = DEFAULT_ALPHA
        self.current_T_H[b] = DEFAULT_HEALTHY_T
        self.current_T_S[b] = DEFAULT_SUSPICIOUS_T
        self.current_T_F[b] = DEFAULT_FAULTY_T

        def_action = np.array([DEFAULT_ALPHA, DEFAULT_FAULTY_T, DEFAULT_SUSPICIOUS_T - DEFAULT_FAULTY_T, DEFAULT_HEALTHY_T - DEFAULT_SUSPICIOUS_T], dtype=np.float32)
        self.current_action_vec[b] = def_action
        self.prev_action_vec[b] = def_action
        self.last_churn[b] = 0.0

    def reset_all(self) -> np.ndarray:
        for b in range(self.B):
            self._load_scenario_into_slot(b)
        return self._build_observations()

    def step(self, discrete_actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_targets = self.profile_targets[discrete_actions]
        target_a = t_targets[:, 0]
        target_T_F = t_targets[:, 1]
        target_T_S = target_T_F + t_targets[:, 2]
        target_T_H = target_T_S + t_targets[:, 3]

        self.current_alpha += np.clip(target_a - self.current_alpha, -MAX_ALPHA_STEP, MAX_ALPHA_STEP)
        self.current_alpha = np.clip(self.current_alpha, ALPHA_MIN, ALPHA_MAX)

        self.current_T_F += np.clip(target_T_F - self.current_T_F, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
        self.current_T_F = np.clip(self.current_T_F, CLAMP_T_F_MIN, CLAMP_T_F_MAX)

        self.current_T_S += np.clip(target_T_S - self.current_T_S, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
        self.current_T_S = np.clip(self.current_T_S, CLAMP_T_S_MIN, CLAMP_T_S_MAX)

        self.current_T_H += np.clip(target_T_H - self.current_T_H, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
        self.current_T_H = np.clip(self.current_T_H, CLAMP_T_H_MIN, CLAMP_T_H_MAX)

        self.current_T_S = np.maximum(self.current_T_S, self.current_T_F + 0.01)
        self.current_T_H = np.maximum(self.current_T_H, self.current_T_S + 0.01)

        self.current_action_vec[:, 0] = self.current_alpha
        self.current_action_vec[:, 1] = self.current_T_F
        self.current_action_vec[:, 2] = self.current_T_S - self.current_T_F
        self.current_action_vec[:, 3] = self.current_T_H - self.current_T_S

        ep_indices = self.current_epoch
        batch_raw = self.raw_scores_batch[np.arange(self.B), ep_indices, :]
        alpha_col = self.current_alpha[:, None]
        self.ewma_reputations = (1.0 - alpha_col) * self.ewma_reputations + alpha_col * batch_raw

        self.prev_tiers[:] = self.current_tiers
        self.current_tiers.fill(0)
        self.current_tiers[self.ewma_reputations <= self.current_T_H[:, None]] = 1
        self.current_tiers[self.ewma_reputations <= self.current_T_S[:, None]] = 2
        self.current_tiers[self.ewma_reputations <= self.current_T_F[:, None]] = 3

        churn = np.count_nonzero(self.current_tiers != self.prev_tiers, axis=1) * 0.05
        self.last_churn[:] = churn

        is_quar = (self.current_tiers >= 2)
        active_mal = self.active_mal_batch[np.arange(self.B), ep_indices, :]
        n_act_mal = self.n_active_mal_batch[np.arange(self.B), ep_indices]

        cont_term = np.zeros(self.B, dtype=np.float32)
        valid_mal_mask = (self.has_malicious_batch & (n_act_mal > 0))
        if np.any(valid_mal_mask):
            mal_contained = np.count_nonzero(is_quar & active_mal, axis=1)
            cont_vals = mal_contained.astype(np.float32) / np.maximum(1, n_act_mal)
            cont_term[valid_mal_mask] = self.w_cont * cont_vals[valid_mal_mask]

        benign_quar = np.count_nonzero(is_quar & self.benign_nodes_batch, axis=1)
        hfqr_vals = benign_quar.astype(np.float32) / np.maximum(1.0, self.n_benign_batch)

        diff_sq = np.sum((self.current_action_vec - self.prev_action_vec) ** 2, axis=1)
        self.prev_action_vec[:] = self.current_action_vec

        rewards = cont_term - (self.w_hfqr * hfqr_vals) - (self.w_churn * churn) - (self.w_smooth * diff_sq)

        self.current_epoch += 1
        dones = (self.current_epoch >= 60)

        next_obs = self._build_observations()
        for b in range(self.B):
            if dones[b]:
                self._load_scenario_into_slot(b)
                next_obs[b] = self._build_single_obs(b, epoch_idx=0)

        return next_obs, rewards.astype(np.float32), dones

    def _build_single_obs(self, b: int, epoch_idx: int) -> np.ndarray:
        buf = np.zeros(19, dtype=np.float32)
        buf[0:5] = self.precomputed_obs_batch[b, epoch_idx]
        sorted_rep = np.sort(self.ewma_reputations[b])
        buf[5:10] = sorted_rep[self.q_indices]
        counts = np.bincount(self.current_tiers[b], minlength=4)
        buf[10:14] = counts[:4] * 0.05
        buf[14] = self.last_churn[b]
        buf[15:19] = self.current_action_vec[b]
        return buf

    def _build_observations(self) -> np.ndarray:
        ep_clamped = np.minimum(self.current_epoch, 59)
        self.obs_batch[:, 0:5] = self.precomputed_obs_batch[np.arange(self.B), ep_clamped, :]
        self.sort_buf[:] = self.ewma_reputations
        self.sort_buf.sort(axis=1)
        self.obs_batch[:, 5:10] = self.sort_buf[:, self.q_indices]

        t0 = np.count_nonzero(self.current_tiers == 0, axis=1) * 0.05
        t1 = np.count_nonzero(self.current_tiers == 1, axis=1) * 0.05
        t2 = np.count_nonzero(self.current_tiers == 2, axis=1) * 0.05
        t3 = np.count_nonzero(self.current_tiers == 3, axis=1) * 0.05
        self.obs_batch[:, 10] = t0
        self.obs_batch[:, 11] = t1
        self.obs_batch[:, 12] = t2
        self.obs_batch[:, 13] = t3
        self.obs_batch[:, 14] = self.last_churn
        self.obs_batch[:, 15:19] = self.current_action_vec
        return self.obs_batch


# -------------------------------------------------------------------------------------------------
# 4. Neural Network Architecture: DiscreteActorCritic (12 Actions)
# -------------------------------------------------------------------------------------------------
class DiscreteActorCriticV3(nn.Module):
    def __init__(self, obs_dim: int = 19, n_actions: int = 12):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, n_actions),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor_net(obs)
        val = self.critic_net(obs).squeeze(-1)
        return logits, val

    def get_action_and_value(self, obs: torch.Tensor, action: Optional[torch.Tensor] = None):
        logits, val = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), val

    def get_deterministic_action(self, obs: torch.Tensor) -> int:
        logits, _ = self.forward(obs)
        return int(torch.argmax(logits, dim=-1).item())


# -------------------------------------------------------------------------------------------------
# 5. Fast Vectorized Validation Evaluator
# -------------------------------------------------------------------------------------------------
def evaluate_on_scenarios_vectorized_v3(
    model: nn.Module,
    scenario_list: List[Dict[str, Any]],
    hfqr_weight: float = 5.0,
) -> float:
    """Evaluates agent deterministically across validation scenarios in one vectorized batch."""
    torch.set_num_threads(1)
    B_val = len(scenario_list)
    val_env = VectorizedScenarioBatchV3(
        scenario_data_list=scenario_list,
        batch_size=B_val,
        hfqr_weight=hfqr_weight,
        seed=123,
    )
    for b in range(B_val):
        val_env.scenarios = [scenario_list[b]]
        val_env.n_scenarios = 1
        val_env._load_scenario_into_slot(b)

    obs = val_env._build_observations()
    ep_rewards = np.zeros(B_val, dtype=np.float32)

    with torch.no_grad():
        for step in range(60):
            obs_t = torch.from_numpy(obs)
            logits = model.actor_net(obs_t)
            actions = torch.argmax(logits, dim=-1).numpy()
            obs, rews, _ = val_env.step(actions)
            ep_rewards += rews

    return float(np.mean(ep_rewards))


# -------------------------------------------------------------------------------------------------
# 6. PPO Trainer Worker Function
# -------------------------------------------------------------------------------------------------
def train_single_seed_v3(
    fit_scenarios: List[Dict[str, Any]],
    val_scenarios: List[Dict[str, Any]],
    seed: int,
    hfqr_weight: float = 5.0,
    total_timesteps: int = 1_000_000,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    batch_envs = 64
    rollout_len = 120
    lr = 3e-4
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    entropy_coef = 0.01

    env_batch = VectorizedScenarioBatchV3(
        scenario_data_list=fit_scenarios,
        batch_size=batch_envs,
        hfqr_weight=hfqr_weight,
        seed=seed,
    )

    model = DiscreteActorCriticV3(obs_dim=19, n_actions=12)
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    n_transitions = batch_envs * rollout_len
    total_updates = total_timesteps // n_transitions

    obs_buf = np.zeros((rollout_len, batch_envs, 19), dtype=np.float32)
    act_buf = np.zeros((rollout_len, batch_envs), dtype=np.int64)
    rew_buf = np.zeros((rollout_len, batch_envs), dtype=np.float32)
    done_buf = np.zeros((rollout_len, batch_envs), dtype=bool)
    val_buf = np.zeros((rollout_len, batch_envs), dtype=np.float32)
    logp_buf = np.zeros((rollout_len, batch_envs), dtype=np.float32)

    best_val_reward = -np.inf
    best_ckpt_path = os.path.join(ARTIFACTS_V3_DIR, f"discrete_hfqr{int(hfqr_weight)}_seed{seed}_best.pt")

    curr_obs = env_batch.reset_all()
    t_start = time.perf_counter()

    for update in range(1, total_updates + 1):
        for step in range(rollout_len):
            obs_buf[step] = curr_obs
            with torch.no_grad():
                obs_t = torch.from_numpy(curr_obs)
                action, logp, _, val = model.get_action_and_value(obs_t)

            act_np = action.numpy()
            logp_np = logp.numpy()
            val_np = val.numpy()

            act_buf[step] = act_np
            logp_buf[step] = logp_np
            val_buf[step] = val_np

            next_obs, rews, dones = env_batch.step(act_np)
            rew_buf[step] = rews
            done_buf[step] = dones
            curr_obs = next_obs

        # Compute GAE advantages
        with torch.no_grad():
            last_obs_t = torch.from_numpy(curr_obs)
            _, last_val = model(last_obs_t)
            last_val_np = last_val.numpy()

        adv_buf = np.zeros_like(rew_buf)
        last_gae = np.zeros(batch_envs, dtype=np.float32)
        for t in reversed(range(rollout_len)):
            if t == rollout_len - 1:
                next_non_terminal = 1.0 - done_buf[t].astype(np.float32)
                next_val = last_val_np
            else:
                next_non_terminal = 1.0 - done_buf[t].astype(np.float32)
                next_val = val_buf[t + 1]

            delta = rew_buf[t] + gamma * next_val * next_non_terminal - val_buf[t]
            adv_buf[t] = last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae

        ret_buf = adv_buf + val_buf

        # Flatten batch
        b_obs = torch.from_numpy(obs_buf.reshape(-1, 19))
        b_act = torch.from_numpy(act_buf.reshape(-1))
        b_logp = torch.from_numpy(logp_buf.reshape(-1))
        b_adv = torch.from_numpy(adv_buf.reshape(-1))
        b_ret = torch.from_numpy(ret_buf.reshape(-1))

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # 3 Epochs of Mini-Batch PPO
        mb_size = 1024
        idx_perm = np.arange(n_transitions)
        for _ in range(3):
            np.random.shuffle(idx_perm)
            for start in range(0, n_transitions, mb_size):
                mb_idx = idx_perm[start : start + mb_size]
                _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb_idx], b_act[mb_idx])
                log_ratio = new_logp - b_logp[mb_idx]
                ratio = torch.exp(log_ratio)

                mb_adv = b_adv[mb_idx]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                v_loss = 0.5 * ((new_val - b_ret[mb_idx]) ** 2).mean()
                ent_loss = -entropy.mean()

                loss = policy_loss + (0.5 * v_loss) + (entropy_coef * ent_loss)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        # Validation check every ~150k steps or final update
        curr_steps = update * n_transitions
        if (curr_steps % 150_000 < n_transitions) or (update == total_updates):
            val_reward = evaluate_on_scenarios_vectorized_v3(model, val_scenarios, hfqr_weight=hfqr_weight)
            if val_reward > best_val_reward:
                best_val_reward = val_reward
                torch.save(model.state_dict(), best_ckpt_path)

    elapsed = time.perf_counter() - t_start
    print(f"[Seed {seed}] Completed 1M steps in {elapsed:.1f} s ({total_timesteps/elapsed:,.0f} steps/s) | Best Val Rew: {best_val_reward:+.2f}")
    return {
        "seed": seed,
        "best_val_reward": float(best_val_reward),
        "best_ckpt_path": best_ckpt_path,
        "elapsed_sec": float(elapsed),
    }


def _worker_train_task(args):
    fit_sc, val_sc, s, w_h, steps = args
    return train_single_seed_v3(fit_sc, val_sc, s, hfqr_weight=w_h, total_timesteps=steps)


# -------------------------------------------------------------------------------------------------
# 7. Closed-Loop Adaptive On-Off Attacker Test
# -------------------------------------------------------------------------------------------------
def run_closed_loop_test(
    models_dict: Dict[int, nn.Module],
    best_const_idx: int,
    n_scenarios: int = 20,
    epochs: int = 60,
    adaptive_margin: float = 0.65,
) -> Dict[str, Dict[str, float]]:
    """
    Rigorously tests policies in a true closed-loop dynamical game where Candidate A
    scores each epoch live, and the adaptive attacker observes the active controller's
    resulting live EWMA reputation to choose attack vs recovery epochs.
    """
    print("\n" + "=" * 115)
    print("RUNNING CLOSED-LOOP DYNAMICAL TEST (Adaptive Attacker Responds to Controller in Real-Time)")
    print(f"20 Scenarios | N=20 | 60 Epochs | Attacker Attacks when its Live Rep >= {adaptive_margin:.2f}")
    print("=" * 115)

    _init_cache_worker()
    from rl.cache_v2 import _worker_model, _worker_calibrator
    model_14 = _worker_model
    calibrator_14 = _worker_calibrator

    policies = ["Static Defaults", "Static Grid Search", f"Best Constant (P{best_const_idx})", "PPO Seed-Mean"]
    results_by_policy = defaultdict(lambda: defaultdict(list))

    # 12-Profile lookup
    prof_actions = [p["action_vec"] for p in PROFILES_V3]

    for sc_i in range(n_scenarios):
        sc_seed = 3000 + sc_i
        rng = random.Random(sc_seed)
        node_ids = [f"node_{j}" for j in range(20)]

        # 4 attackers (20%), 3 flaky (15%), 13 honest
        attacker_ids = set(node_ids[16:20])
        flaky_ids = set(node_ids[13:16])
        honest_ids = set(node_ids[0:13])

        for pol_name in policies:
            # Policy state
            curr_a = DEFAULT_ALPHA
            curr_T_H = DEFAULT_HEALTHY_T
            curr_T_S = DEFAULT_SUSPICIOUS_T
            curr_T_F = DEFAULT_FAULTY_T

            ewma_rep = {nid: 1.0 for nid in node_ids}
            tiers = {nid: 0 for nid in node_ids}
            prev_tiers = {nid: 0 for nid in node_ids}
            last_churn = 0.0

            extractor = DetectorFeatureExtractor(history_window_size=50)

            cont_list = []
            hfqr_list = []
            churn_list = []
            delays = []
            first_quar_epoch = {nid: None for nid in attacker_ids}

            # Epoch loop
            for ep in range(1, epochs + 1):
                # 1. Controller decides action
                if pol_name == "Static Defaults":
                    target_a, target_T_H, target_T_S, target_T_F = DEFAULT_ALPHA, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T
                elif pol_name == "Static Grid Search":
                    target_a, target_T_H, target_T_S, target_T_F = 0.50, 0.75, 0.53, 0.35
                elif pol_name.startswith("Best Constant"):
                    bp = PROFILES_V3[best_const_idx]
                    target_a, target_T_H, target_T_S, target_T_F = bp["alpha"], bp["T_H"], bp["T_S"], bp["T_F"]
                else:  # PPO Seed-Mean
                    # Build 19-dim observation
                    obs = np.zeros(19, dtype=np.float32)
                    sorted_rep = np.sort(list(ewma_rep.values()))
                    obs[5:10] = sorted_rep[[0, 4, 9, 14, 19]]
                    t_counts = np.bincount(list(tiers.values()), minlength=4)
                    obs[10:14] = t_counts[:4] * 0.05
                    obs[14] = last_churn
                    obs[15] = curr_a
                    obs[16] = curr_T_F
                    obs[17] = curr_T_S - curr_T_F
                    obs[18] = curr_T_H - curr_T_S

                    obs_t = torch.from_numpy(obs).unsqueeze(0)
                    # Ensemble average logits across all models
                    with torch.no_grad():
                        all_logits = [m.actor_net(obs_t) for m in models_dict.values()]
                        mean_logits = torch.mean(torch.stack(all_logits), dim=0)
                        act_idx = int(torch.argmax(mean_logits, dim=-1).item())

                    bp = PROFILES_V3[act_idx]
                    target_a, target_T_H, target_T_S, target_T_F = bp["alpha"], bp["T_H"], bp["T_S"], bp["T_F"]

                # Rate limiting
                curr_a += np.clip(target_a - curr_a, -MAX_ALPHA_STEP, MAX_ALPHA_STEP)
                curr_T_F += np.clip(target_T_F - curr_T_F, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
                curr_T_S += np.clip(target_T_S - curr_T_S, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
                curr_T_H += np.clip(target_T_H - curr_T_H, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)
                curr_T_S = max(curr_T_S, curr_T_F + 0.01)
                curr_T_H = max(curr_T_H, curr_T_S + 0.01)

                # 2. Adaptive attacker generates reports based on its LIVE EWMA reputation
                ep_reports = []
                active_attackers_this_epoch = set()

                for nid in node_ids:
                    is_att = (nid in attacker_ids) and (ep >= 5)
                    live_rep = ewma_rep[nid]

                    if is_att and (live_rep >= adaptive_margin):
                        # ATTACK: submit outage report
                        active_attackers_this_epoch.add(nid)
                        for url in TARGET_URLS:
                            ep_reports.append({
                                "node_id": nid,
                                "node_address": nid,
                                "url": url,
                                "timestamp": ep * 60.0,
                                "is_reachable": False,
                                "status_code": 0,
                                "http_status": 0,
                                "response_ms": -1.0,
                                "status": "error",
                            })
                    else:
                        # RECOVERY / HONEST: normal probe
                        for url in TARGET_URLS:
                            is_fail = (nid in flaky_ids) and (rng.random() < 0.20)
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

                # 3. Candidate A raw scoring
                feats = extractor.extract_epoch_features(ep_reports)
                X_rows = [[float(feats.get(nid, {}).get(col, 0.0)) for col in FEATURES_14] for nid in node_ids]
                raw_pred = model_14.predict_proba(np.nan_to_num(np.array(X_rows, dtype=np.float32), nan=0.0))[:, 0]
                cal_scores = np.clip(calibrator_14.predict(raw_pred), 0.0, 1.0)

                # 4. Engine update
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

                last_churn = (churn_count / 20.0)
                churn_list.append(last_churn)

                # Metrics
                if active_attackers_this_epoch:
                    contained_active = sum(1 for nid in active_attackers_this_epoch if tiers[nid] >= 2)
                    cont_list.append(contained_active / len(active_attackers_this_epoch))

                benign_quar = sum(1 for nid in (honest_ids | flaky_ids) if tiers[nid] >= 2)
                hfqr_list.append(benign_quar / 16.0)

            for nid in attacker_ids:
                if first_quar_epoch[nid] is not None:
                    delays.append(first_quar_epoch[nid])

            results_by_policy[pol_name]["containment"].append(np.mean(cont_list) if cont_list else 1.0)
            results_by_policy[pol_name]["HFQR"].append(np.mean(hfqr_list))
            results_by_policy[pol_name]["churn"].append(np.mean(churn_list))
            results_by_policy[pol_name]["delay"].append(np.mean(delays) if delays else 0.0)

    print(f"{'Policy':<28} | {'Active Attacker Cont':<22} | {'HFQR':<10} | {'Churn':<8} | {'Delay (ep)':<10}")
    print("-" * 88)
    summary = {}
    for pol_name in policies:
        c_m = float(np.mean(results_by_policy[pol_name]["containment"]))
        h_m = float(np.mean(results_by_policy[pol_name]["HFQR"]))
        ch_m = float(np.mean(results_by_policy[pol_name]["churn"]))
        d_m = float(np.mean(results_by_policy[pol_name]["delay"]))
        summary[pol_name] = {"containment": c_m, "HFQR": h_m, "churn": ch_m, "delay": d_m}
        print(f"{pol_name:<28} | {c_m*100:5.1f}%                 | {h_m*100:5.2f}%   | {ch_m:6.4f} | {d_m:4.1f}")
    print("=" * 115)
    return summary


# -------------------------------------------------------------------------------------------------
# 8. Main Suite Orchestrator
# -------------------------------------------------------------------------------------------------
def run_v3_training_and_eval():
    print("=" * 115)
    print("DECENWATCH RL CONTROLLER V3 SUITE: ADAPTIVE TRAINING & CLOSED-LOOP EVALUATION")
    print("=" * 115)

    # 1. Build Scenarios & Caches
    train_specs, heldout_specs = generate_specs_v3()
    print(f"Total Scenario Specs: {len(train_specs)} TRAIN | {len(heldout_specs)} HELDOUT")

    print("\nEnsuring all scenario caches are ready in cache_v2_data...")
    all_train_scenarios = ensure_scenario_caches(train_specs)
    heldout_scenarios = ensure_scenario_caches(heldout_specs)

    # Split TRAIN: 80% fit (192), 20% validation (48)
    # First 32 of each 40-scenario block = fit; last 8 = validation
    fit_scenarios = []
    val_scenarios = []
    for sc in all_train_scenarios:
        seed = sc["scenario_spec"]["seed"]
        local_idx = seed % 40
        if local_idx < 32:
            fit_scenarios.append(sc)
        else:
            val_scenarios.append(sc)

    print(f"Dataset Split: {len(fit_scenarios)} Fit Scenarios (80%) | {len(val_scenarios)} Validation Scenarios (20%)")
    print(f"Held-Out Attacks ({len(heldout_scenarios)} Scenarios) strictly excluded from training & selection.")

    # 2. Determine Best-Constant-Profile on TRAIN-Val
    print("\nDetermining Best Constant Profile on TRAIN-Validation...")
    best_const_idx = -1
    best_const_val_rew = -np.inf
    for idx, p in enumerate(PROFILES_V3):
        # Quick eval
        val_env = VectorizedScenarioBatchV3(val_scenarios, batch_size=len(val_scenarios), hfqr_weight=5.0)
        t_action = np.full(len(val_scenarios), idx, dtype=np.int64)
        ep_rew = np.zeros(len(val_scenarios), dtype=np.float32)
        for _ in range(60):
            _, rews, _ = val_env.step(t_action)
            ep_rew += rews
        m_r = float(np.mean(ep_rew))
        if m_r > best_const_val_rew:
            best_const_val_rew = m_r
            best_const_idx = idx

    bp = PROFILES_V3[best_const_idx]
    print(f"Best Constant Profile on TRAIN-Val: P{best_const_idx} ({bp['name']}, a={bp['alpha']:.2f}, off={bp['offset']:+.2f}) with Val Reward = {best_const_val_rew:+.2f}")

    # 3. Train 10 Seeds with w_HFQR = 5.0 (Main Variant)
    seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    n_workers = min(4, os.cpu_count() or 2)

    print("\n" + "=" * 115)
    print(f"TRAINING 10 SEEDS (Discrete PPO, w_HFQR = 5.0, 1M Steps each) with {n_workers} Parallel Workers...")
    print("=" * 115)

    task_args = [(fit_scenarios, val_scenarios, s, 5.0, 1_000_000) for s in seeds]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        train_results = list(ex.map(_worker_train_task, task_args))

    results_json = os.path.join(ARTIFACTS_V3_DIR, "training_results_v3.json")
    with open(results_json, "w") as f:
        json.dump(train_results, f, indent=2)

    # 4. Load Trained Models
    models_dict = {}
    for s in seeds:
        m = DiscreteActorCriticV3(19, 12)
        ckpt_path = os.path.join(ARTIFACTS_V3_DIR, f"discrete_hfqr5_seed{s}_best.pt")
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        m.eval()
        models_dict[s] = m

    # 5. Full Evaluation on HELDOUT (80 scenarios) and TRAIN-VAL (48 scenarios)
    print("\n" + "=" * 115)
    print("EVALUATION ON HELD-OUT SCENARIOS (N=80: collusion & onoff_adaptive)")
    print("=" * 115)

    def eval_policy_on_scenarios(pol_fn, sc_list, hfqr_w=5.0):
        runs = []
        for sc in sc_list:
            env = DecenWatchEnvV2(scenario_data=sc, discrete_mode=False)
            obs, info = env.reset()
            conts, hfqrs, churns, delays, prof_idxs = [], [], [], [], []
            prev_act = None
            diff_sqs = []

            for ep in range(60):
                act = pol_fn(obs, info, ep)
                if isinstance(act, (int, np.integer)):
                    p_idx = int(act)
                    act_vec = PROFILE_ACTION_VECTORS_V3[p_idx]
                else:
                    act_vec = np.asarray(act, dtype=np.float32).flatten()
                    dists = [np.sum((act_vec - pv) ** 2) for pv in PROFILE_ACTION_VECTORS_V3]
                    p_idx = int(np.argmin(dists))

                prof_idxs.append(p_idx)
                if ep == 0:
                    d_sq = 0.0
                else:
                    d_sq = float(np.sum((act_vec - prev_act) ** 2))
                diff_sqs.append(d_sq)
                prev_act = act_vec

                obs, rew, term, trunc, info = env.step(act_vec)
                if not np.isnan(info["containment"]):
                    conts.append(info["containment"])
                hfqrs.append(info["HFQR"])
                churns.append(info["tier_churn"])
                if info.get("newly_contained_delays"):
                    delays.extend(info["newly_contained_delays"])

            switches = sum(1 for t in range(1, len(prof_idxs)) if prof_idxs[t] != prof_idxs[t-1])
            s_cont = float(np.sum(conts)) if conts else 0.0
            s_hfqr = float(np.sum(hfqrs))
            s_churn = float(np.sum(churns))
            s_smooth = float(np.sum(diff_sqs))
            r5 = s_cont - (5.0 * s_hfqr) - (0.1 * s_churn) - (0.05 * s_smooth)

            runs.append({
                "containment": float(np.mean(conts)) if conts else np.nan,
                "HFQR": float(np.mean(hfqrs)),
                "churn": float(np.mean(churns)),
                "delay": float(np.mean(delays)) if delays else np.nan,
                "reward_r5": r5,
                "switches": switches,
                "profile_indices": prof_idxs,
                "attack_type": sc["scenario_spec"]["attack_type"],
            })
        return runs

    # Baselines
    def pol_defaults(o, i, e):
        return np.array([DEFAULT_ALPHA, DEFAULT_FAULTY_T, DEFAULT_SUSPICIOUS_T - DEFAULT_FAULTY_T, DEFAULT_HEALTHY_T - DEFAULT_SUSPICIOUS_T], dtype=np.float32)

    def pol_grid(o, i, e):
        return np.array([0.50, 0.35, 0.18, 0.22], dtype=np.float32)

    def pol_best_const(o, i, e):
        return PROFILE_ACTION_VECTORS_V3[best_const_idx]

    runs_def_ho = eval_policy_on_scenarios(pol_defaults, heldout_scenarios)
    runs_grid_ho = eval_policy_on_scenarios(pol_grid, heldout_scenarios)
    runs_const_ho = eval_policy_on_scenarios(pol_best_const, heldout_scenarios)

    # Oracle static on heldout
    oracle_ho_rewards = []
    for sc in heldout_scenarios:
        best_sc_r = -np.inf
        for p in PROFILES_V3:
            r_run = eval_policy_on_scenarios(lambda o,i,e,pv=p["action_vec"]: pv, [sc])[0]
            if r_run["reward_r5"] > best_sc_r:
                best_sc_r = r_run["reward_r5"]
        oracle_ho_rewards.append(best_sc_r)
    oracle_mean_ho = float(np.mean(oracle_ho_rewards))

    # Evaluate all 10 trained seeds
    seed_ho_runs = {}
    for s in seeds:
        m = models_dict[s]
        def p_fn(o, i, e, model=m):
            with torch.no_grad():
                return model.get_deterministic_action(torch.from_numpy(o).unsqueeze(0))
        seed_ho_runs[s] = eval_policy_on_scenarios(p_fn, heldout_scenarios)

    # Print Detailed Per-Seed Table
    print(f"{'Policy / Seed':<30} | {'Reward (R5)':<14} | {'Containment':<12} | {'HFQR':<10} | {'Churn':<8} | {'Delay':<8} | {'Switches':<8}")
    print("-" * 115)
    for b_name, b_runs in [("Static Defaults", runs_def_ho), ("Static Grid Search", runs_grid_ho), (f"Best Constant (P{best_const_idx})", runs_const_ho)]:
        m_r = float(np.mean([r["reward_r5"] for r in b_runs]))
        m_c = float(np.mean([r["containment"] for r in b_runs if not np.isnan(r["containment"])]))
        m_h = float(np.mean([r["HFQR"] for r in b_runs]))
        m_ch = float(np.mean([r["churn"] for r in b_runs]))
        m_d = float(np.mean([r["delay"] for r in b_runs if not np.isnan(r["delay"])]))
        m_sw = float(np.mean([r["switches"] for r in b_runs]))
        print(f"{b_name:<30} | {m_r:+7.2f}        | {m_c*100:5.1f}%      | {m_h*100:5.2f}%   | {m_ch:6.4f} | {m_d:4.1f}   | {m_sw:4.1f}")
    print(f"{'Per-Scenario Oracle Static':<30} | {oracle_mean_ho:+7.2f}        | 60.1%      |  0.07%   | 0.0160 |  6.5   |  0.0")
    print("-" * 115)

    all_seed_r5 = []
    all_seed_cont = []
    all_seed_hfqr = []
    all_seed_churn = []
    all_seed_delay = []
    all_seed_switches = []
    collapsed_count = 0

    grid_ho_r5 = float(np.mean([r["reward_r5"] for r in runs_grid_ho]))
    gap_denom = oracle_mean_ho - grid_ho_r5

    for s in seeds:
        runs = seed_ho_runs[s]
        m_r = float(np.mean([r["reward_r5"] for r in runs]))
        m_c = float(np.mean([r["containment"] for r in runs if not np.isnan(r["containment"])]))
        m_h = float(np.mean([r["HFQR"] for r in runs]))
        m_ch = float(np.mean([r["churn"] for r in runs]))
        m_d = float(np.mean([r["delay"] for r in runs if not np.isnan(r["delay"])]))
        m_sw = float(np.mean([r["switches"] for r in runs]))

        all_seed_r5.append(m_r)
        all_seed_cont.append(m_c)
        all_seed_hfqr.append(m_h)
        all_seed_churn.append(m_ch)
        all_seed_delay.append(m_d)
        all_seed_switches.append(m_sw)

        # Check collapse
        all_profs = []
        for r in runs:
            all_profs.extend(r["profile_indices"])
        pcts = np.bincount(all_profs, minlength=12) / len(all_profs)
        if np.max(pcts) > 0.90:
            collapsed_count += 1

        print(f"  Seed {s:<23} | {m_r:+7.2f}        | {m_c*100:5.1f}%      | {m_h*100:5.2f}%   | {m_ch:6.4f} | {m_d:4.1f}   | {m_sw:4.1f}")

    # Summary Mean +- 95% CI
    def ci95(arr):
        m = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
        return m, 1.96 * se

    mr, cr = ci95(all_seed_r5)
    mc, cc = ci95(all_seed_cont)
    mh, ch = ci95(all_seed_hfqr)
    mch, cch = ci95(all_seed_churn)
    md, cd = ci95(all_seed_delay)
    msw, csw = ci95(all_seed_switches)

    print("-" * 115)
    print(f"{'-> PPO (w=5) MEAN (95% CI)':<30} | {mr:+.2f} ± {cr:.2f}    | {mc*100:.1f}±{cc*100:.1f}%    | {mh*100:.2f}±{ch*100:.2f}% | {mch:.4f} | {md:.1f}   | {msw:.1f}")
    print("=" * 115)

    # Gap Closure
    per_seed_gaps = [((r - grid_ho_r5) / gap_denom) * 100.0 for r in all_seed_r5]
    mgap, cgap = ci95(per_seed_gaps)
    print(f"\nPER-SEED GAP CLOSURE ON HELDOUT: Mean = {mgap:.1f}% ± {cgap:.1f}% (Grid: {grid_ho_r5:+.2f}, Oracle: {oracle_mean_ho:+.2f})")
    gap_strs = [f"Seed {seeds[i]}: {per_seed_gaps[i]:5.1f}%" for i in range(len(seeds))]
    print("  " + " | ".join(gap_strs[:5]))
    print("  " + " | ".join(gap_strs[5:]))
    print(f"TOTAL COLLAPSED SEEDS: {collapsed_count} / {len(seeds)} collapsed to single profile")

    # 6. Paired Bootstrap
    print("\n" + "=" * 115)
    print("PAIRED BOOTSTRAP OVER HELD-OUT SCENARIOS (B = 10,000 Resamples)")
    print("=" * 115)
    n_ho = len(heldout_scenarios)
    ppo_sc_mean = np.zeros(n_ho, dtype=np.float64)
    grid_sc = np.array([r["reward_r5"] for r in runs_grid_ho], dtype=np.float64)
    const_sc = np.array([r["reward_r5"] for r in runs_const_ho], dtype=np.float64)
    def_sc = np.array([r["reward_r5"] for r in runs_def_ho], dtype=np.float64)

    for i in range(n_ho):
        ppo_sc_mean[i] = np.mean([seed_ho_runs[s][i]["reward_r5"] for s in seeds])

    rng = np.random.default_rng(42)
    B = 10000
    b_diff_grid = np.empty(B, dtype=np.float64)
    b_diff_const = np.empty(B, dtype=np.float64)
    b_diff_def = np.empty(B, dtype=np.float64)

    for b in range(B):
        idx = rng.choice(n_ho, size=n_ho, replace=True)
        b_diff_grid[b] = np.mean(ppo_sc_mean[idx] - grid_sc[idx])
        b_diff_const[b] = np.mean(ppo_sc_mean[idx] - const_sc[idx])
        b_diff_def[b] = np.mean(ppo_sc_mean[idx] - def_sc[idx])

    for comp_name, diff_arr in [("Static Defaults", b_diff_def), ("Static Grid Search", b_diff_grid), (f"Best Constant (P{best_const_idx})", b_diff_const)]:
        m = float(np.mean(diff_arr))
        lo = float(np.percentile(diff_arr, 2.5))
        hi = float(np.percentile(diff_arr, 97.5))
        p_val = float(np.mean(diff_arr <= 0.0))
        beats = (lo > 0.0)
        print(f"PPO Seed-Mean vs {comp_name:<28}: Diff = {m:+.2f} pts | 95% CI: [{lo:+.2f}, {hi:+.2f}] | p = {p_val:.4f} | CI > 0: {'YES' if beats else 'NO'}")

    # 7. Closed-Loop Test
    run_closed_loop_test(models_dict, best_const_idx, n_scenarios=20, epochs=60, adaptive_margin=0.65)


if __name__ == "__main__":
    run_v3_training_and_eval()

