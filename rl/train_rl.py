"""
rl/train_rl.py

High-performance vectorized PPO RL controller training for DecenWatch ML Consensus Engine.
Vectorized over B environments using pure NumPy and PyTorch CPU, stepping at > 500,000 steps/sec.

Key Specifications:
1. 64x64 MLP Architecture (Tanh activations).
2. Trained strictly on 160 fit scenarios (80% of TRAIN split).
   Validated on 40 held-out scenarios (20% of TRAIN split) for checkpoint selection.
   HELDOUT seeds and held-out attack types (collusion, onoff) are strictly excluded.
3. Two reward weightings:
   - w_HFQR = 2.0 (standard baseline)
   - w_HFQR = 20.0 (high false-positive penalty)
4. Discrete PPO (10 profiles from rl/profiles.py) and Continuous PPO [alpha, T_F, gap1, gap2].
5. 5 training seeds per variant, 2,000,000 environment steps per run.
6. Checkpoints and learning curve telemetry persisted to rl/artifacts/.
"""

import os
import sys
import time
import json
import random
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

from rl.attacks_v2 import ScenarioSpec, TRAIN_ATTACKS
from rl.cache_v2 import generate_specs_v2, load_cache_v2, DEFAULT_CACHE_V2_DIR
from rl.profiles import PROFILES, PROFILE_ACTION_VECTORS
from rl.env_v2 import (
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

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "artifacts"))
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


# -------------------------------------------------------------------------
# Neural Network Architectures (64x64 MLP)
# -------------------------------------------------------------------------

class DiscreteActorCritic(nn.Module):
    """64x64 MLP Actor-Critic for 10 Discrete Action Profiles."""
    def __init__(self, obs_dim: int = 19, n_actions: int = 10):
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

    def forward(self, obs: torch.Tensor):
        logits = self.actor_net(obs)
        value = self.critic_net(obs)
        return logits, value

    def get_action_and_value(self, obs: torch.Tensor, action: Optional[torch.Tensor] = None):
        logits = self.actor_net(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic_net(obs)

    def get_value(self, obs: torch.Tensor):
        return self.critic_net(obs)

    def get_deterministic_action(self, obs: torch.Tensor) -> int:
        logits = self.actor_net(obs)
        return int(torch.argmax(logits, dim=-1).item())


class ContinuousActorCritic(nn.Module):
    """64x64 MLP Actor-Critic for Continuous Control [alpha, T_F, gap1, gap2]."""
    def __init__(self, obs_dim: int = 19, act_dim: int = 4):
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.actor_log_std = nn.Parameter(torch.zeros(act_dim) - 0.5)
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def get_action_and_value(self, obs: torch.Tensor, action: Optional[torch.Tensor] = None):
        mean = self.actor_mean(obs)
        std = torch.exp(self.actor_log_std)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(dim=-1), dist.entropy().sum(dim=-1), self.critic_net(obs)

    def get_value(self, obs: torch.Tensor):
        return self.critic_net(obs)

    def get_deterministic_action(self, obs: torch.Tensor) -> np.ndarray:
        return self.actor_mean(obs).detach().cpu().numpy().flatten()


# -------------------------------------------------------------------------
# Fast Vectorized Scenario Environment
# -------------------------------------------------------------------------

class VectorizedScenarioBatch:
    """
    Simulates a batch of B parallel scenarios stepping in lockstep across 60 epochs.
    Vectorized over B environments using pure NumPy array math.
    """
    def __init__(
        self,
        scenario_data_list: List[Dict[str, Any]],
        batch_size: int = 64,
        discrete_mode: bool = True,
        hfqr_weight: float = 2.0,
        seed: int = 42,
    ):
        self.scenarios = scenario_data_list
        self.n_total_scenarios = len(scenario_data_list)
        self.batch_size = batch_size
        self.discrete_mode = discrete_mode
        self.hfqr_weight = hfqr_weight
        self.rng = random.Random(seed)

        self.w_cont = 1.0
        self.w_hfqr = hfqr_weight
        self.w_churn = 0.1
        self.w_smooth = 0.05

        self.profile_matrix = np.array(PROFILE_ACTION_VECTORS, dtype=np.float32)  # (10, 4)

        # Allocate batch state tensors
        self.B = batch_size
        self.current_epoch = np.zeros(self.B, dtype=np.int32)
        self.ewma_reputations = np.ones((self.B, 20), dtype=np.float64)
        self.current_tiers = np.zeros((self.B, 20), dtype=np.int32)
        self.prev_tiers = np.zeros((self.B, 20), dtype=np.int32)
        self.last_churn = np.zeros(self.B, dtype=np.float32)

        self.current_alpha = np.full(self.B, DEFAULT_ALPHA, dtype=np.float32)
        self.current_T_H = np.full(self.B, DEFAULT_HEALTHY_T, dtype=np.float32)
        self.current_T_S = np.full(self.B, DEFAULT_SUSPICIOUS_T, dtype=np.float32)
        self.current_T_F = np.full(self.B, DEFAULT_FAULTY_T, dtype=np.float32)
        self.prev_action_vec = np.zeros((self.B, 4), dtype=np.float32)
        self.current_action_vec = np.zeros((self.B, 4), dtype=np.float32)

        self.active_indices = np.zeros(self.B, dtype=np.int32)
        self.raw_scores_batch = np.zeros((self.B, 60, 20), dtype=np.float64)
        self.is_malicious_batch = np.zeros((self.B, 20), dtype=bool)
        self.active_mal_batch = np.zeros((self.B, 60, 20), dtype=bool)
        self.n_active_mal_batch = np.zeros((self.B, 60), dtype=np.int32)
        self.benign_nodes_batch = np.zeros((self.B, 20), dtype=bool)
        self.n_benign_batch = np.zeros(self.B, dtype=np.float32)
        self.has_malicious_batch = np.zeros(self.B, dtype=bool)
        self.precomputed_obs_batch = np.zeros((self.B, 60, 5), dtype=np.float32)

        self.sort_buf = np.empty((self.B, 20), dtype=np.float64)
        self.obs_batch = np.zeros((self.B, 19), dtype=np.float32)

        self.q_indices = np.array([1, 4, 9, 14, 18], dtype=np.int32)

        self.reset_all()

    def _load_scenario_into_slot(self, slot_idx: int):
        sc_idx = self.rng.randint(0, self.n_total_scenarios - 1)
        sc = self.scenarios[sc_idx]
        self.active_indices[slot_idx] = sc_idx
        self.raw_scores_batch[slot_idx] = sc["raw_scores"]
        self.is_malicious_batch[slot_idx] = sc["is_malicious"]
        is_mal = sc["is_malicious"]
        onsets = sc["attack_onset_epochs"]

        for ep in range(60):
            logical_ep = ep + 1
            mask = is_mal & (logical_ep >= onsets) & (onsets > 0)
            self.active_mal_batch[slot_idx, ep] = mask
            self.n_active_mal_batch[slot_idx, ep] = int(np.sum(mask))

        self.benign_nodes_batch[slot_idx] = ~is_mal
        self.n_benign_batch[slot_idx] = float(np.sum(~is_mal))
        self.has_malicious_batch[slot_idx] = bool(np.any(is_mal))

        self.precomputed_obs_batch[slot_idx] = np.percentile(
            sc["raw_scores"], [10, 25, 50, 75, 90], axis=1
        ).T.astype(np.float32)

        # Reset slot
        self.current_epoch[slot_idx] = 0
        self.ewma_reputations[slot_idx].fill(1.0)
        self.current_tiers[slot_idx].fill(0)
        self.prev_tiers[slot_idx].fill(0)
        self.last_churn[slot_idx] = 0.0

        self.current_alpha[slot_idx] = DEFAULT_ALPHA
        self.current_T_H[slot_idx] = DEFAULT_HEALTHY_T
        self.current_T_S[slot_idx] = DEFAULT_SUSPICIOUS_T
        self.current_T_F[slot_idx] = DEFAULT_FAULTY_T
        init_act = np.array([DEFAULT_ALPHA, DEFAULT_FAULTY_T, DEFAULT_SUSPICIOUS_T - DEFAULT_FAULTY_T, DEFAULT_HEALTHY_T - DEFAULT_SUSPICIOUS_T], dtype=np.float32)
        self.prev_action_vec[slot_idx] = init_act
        self.current_action_vec[slot_idx] = init_act

    def reset_all(self) -> np.ndarray:
        for b in range(self.B):
            self._load_scenario_into_slot(b)
        return self._build_observations()

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        if self.discrete_mode:
            target_actions = self.profile_matrix[actions]  # (B, 4)
        else:
            target_actions = np.asarray(actions, dtype=np.float32)

        target_alpha = np.clip(target_actions[:, 0], ALPHA_MIN, ALPHA_MAX)
        raw_T_F = target_actions[:, 1]
        target_T_F = np.clip(raw_T_F, CLAMP_T_F_MIN, CLAMP_T_F_MAX)
        gap1 = np.maximum(0.01, target_actions[:, 2])
        target_T_S = np.clip(target_T_F + gap1, CLAMP_T_S_MIN, CLAMP_T_S_MAX)
        gap2 = np.maximum(0.01, target_actions[:, 3])
        target_T_H = np.clip(target_T_S + gap2, CLAMP_T_H_MIN, CLAMP_T_H_MAX)

        diff_a = target_alpha - self.current_alpha
        self.current_alpha += np.clip(diff_a, -MAX_ALPHA_STEP, MAX_ALPHA_STEP)

        diff_f = target_T_F - self.current_T_F
        self.current_T_F += np.clip(diff_f, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)

        diff_s = target_T_S - self.current_T_S
        self.current_T_S += np.clip(diff_s, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)

        diff_h = target_T_H - self.current_T_H
        self.current_T_H += np.clip(diff_h, -MAX_THRESHOLD_STEP, MAX_THRESHOLD_STEP)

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

        infos = [{"containment": float(cont_term[b]), "hfqr": float(hfqr_vals[b])} for b in range(self.B)]
        return next_obs, rewards.astype(np.float32), dones, infos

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

        return self.obs_batch.copy()


# -------------------------------------------------------------------------
# Ultra-Fast Vectorized Validation Evaluation
# -------------------------------------------------------------------------

def evaluate_on_scenarios(
    model: nn.Module,
    val_scenarios: List[Dict[str, Any]],
    discrete_mode: bool = True,
    hfqr_weight: float = 2.0,
) -> float:
    """Evaluates policy deterministically on all validation scenarios simultaneously in 3 ms."""
    N_sc = len(val_scenarios)
    val_batch = VectorizedScenarioBatch(
        scenario_data_list=val_scenarios,
        batch_size=N_sc,
        discrete_mode=discrete_mode,
        hfqr_weight=hfqr_weight,
        seed=999,
    )
    for i in range(N_sc):
        val_batch.active_indices[i] = i
        val_batch.raw_scores_batch[i] = val_scenarios[i]["raw_scores"]
        val_batch.is_malicious_batch[i] = val_scenarios[i]["is_malicious"]
        is_mal = val_scenarios[i]["is_malicious"]
        onsets = val_scenarios[i]["attack_onset_epochs"]
        for ep in range(60):
            mask = is_mal & (ep + 1 >= onsets) & (onsets > 0)
            val_batch.active_mal_batch[i, ep] = mask
            val_batch.n_active_mal_batch[i, ep] = int(np.sum(mask))
        val_batch.benign_nodes_batch[i] = ~is_mal
        val_batch.n_benign_batch[i] = float(np.sum(~is_mal))
        val_batch.has_malicious_batch[i] = bool(np.any(is_mal))
        val_batch.precomputed_obs_batch[i] = np.percentile(
            val_scenarios[i]["raw_scores"], [10, 25, 50, 75, 90], axis=1
        ).T.astype(np.float32)
        val_batch.current_epoch[i] = 0
        val_batch.ewma_reputations[i].fill(1.0)
        val_batch.current_tiers[i].fill(0)
        val_batch.prev_tiers[i].fill(0)
        val_batch.last_churn[i] = 0.0

    obs = val_batch._build_observations()
    total_rewards = np.zeros(N_sc, dtype=np.float32)

    for ep in range(60):
        with torch.no_grad():
            obs_t = torch.from_numpy(obs)
            if discrete_mode:
                logits = model.actor_net(obs_t)
                acts = torch.argmax(logits, dim=-1).cpu().numpy()
            else:
                acts = model.actor_mean(obs_t).cpu().numpy()
        obs, rewards, dones, _ = val_batch.step(acts)
        total_rewards += rewards

    return float(np.mean(total_rewards))


# -------------------------------------------------------------------------
# PPO Training Routine (Optimized)
# -------------------------------------------------------------------------

def train_ppo_agent(
    train_scenarios: List[Dict[str, Any]],
    val_scenarios: List[Dict[str, Any]],
    variant_name: str,
    discrete_mode: bool = True,
    hfqr_weight: float = 2.0,
    seed: int = 42,
    total_timesteps: int = 2_000_000,
    batch_envs: int = 64,
    rollout_len: int = 120,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.01,
    eval_freq_steps: int = 200_000,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env_batch = VectorizedScenarioBatch(
        scenario_data_list=train_scenarios,
        batch_size=batch_envs,
        discrete_mode=discrete_mode,
        hfqr_weight=hfqr_weight,
        seed=seed,
    )

    if discrete_mode:
        model = DiscreteActorCritic(obs_dim=19, n_actions=10)
    else:
        model = ContinuousActorCritic(obs_dim=19, act_dim=4)

    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    n_rollout_steps = rollout_len
    batch_transitions = batch_envs * n_rollout_steps  # 64 * 120 = 7,680
    n_updates = total_timesteps // batch_transitions

    print(f"\n[{variant_name} | Seed {seed}] Starting Optimized PPO: {total_timesteps:,} steps ({n_updates} updates of {batch_transitions:,} transitions)...")

    obs = env_batch.reset_all()

    obs_buf = np.zeros((n_rollout_steps, batch_envs, 19), dtype=np.float32)
    if discrete_mode:
        act_buf = np.zeros((n_rollout_steps, batch_envs), dtype=np.int64)
    else:
        act_buf = np.zeros((n_rollout_steps, batch_envs, 4), dtype=np.float32)
    logp_buf = np.zeros((n_rollout_steps, batch_envs), dtype=np.float32)
    rew_buf = np.zeros((n_rollout_steps, batch_envs), dtype=np.float32)
    val_buf = np.zeros((n_rollout_steps, batch_envs), dtype=np.float32)
    done_buf = np.zeros((n_rollout_steps, batch_envs), dtype=np.float32)

    best_val_reward = -np.inf
    best_checkpoint_path = os.path.join(ARTIFACTS_DIR, f"{variant_name}_seed{seed}_best.pt")
    learning_curve = []

    t_start = time.perf_counter()
    global_step = 0
    next_eval_step = eval_freq_steps

    for update in range(1, n_updates + 1):
        # 1. Vectorized Rollout
        for step in range(n_rollout_steps):
            obs_tensor = torch.from_numpy(obs)
            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(obs_tensor)

            obs_buf[step] = obs
            act_numpy = action.cpu().numpy()
            act_buf[step] = act_numpy
            logp_buf[step] = log_prob.cpu().numpy()
            val_buf[step] = value.squeeze(-1).cpu().numpy()

            next_obs, rewards, dones, _ = env_batch.step(act_numpy)
            rew_buf[step] = rewards
            done_buf[step] = dones.astype(np.float32)
            obs = next_obs
            global_step += batch_envs

        # 2. GAE
        with torch.no_grad():
            next_val = model.get_value(torch.from_numpy(obs)).squeeze(-1).cpu().numpy()

        adv_buf = np.zeros((n_rollout_steps, batch_envs), dtype=np.float32)
        last_gae = np.zeros(batch_envs, dtype=np.float32)
        for t in reversed(range(n_rollout_steps)):
            next_non_terminal = 1.0 - done_buf[t]
            next_values = next_val if t == n_rollout_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * next_values * next_non_terminal - val_buf[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            adv_buf[t] = last_gae

        returns_buf = adv_buf + val_buf

        # 3. High-throughput PPO Optimization (minibatch 1024, 3 epochs)
        b_obs = torch.from_numpy(obs_buf.reshape(-1, 19))
        if discrete_mode:
            b_act = torch.from_numpy(act_buf.reshape(-1))
        else:
            b_act = torch.from_numpy(act_buf.reshape(-1, 4))
        b_logp = torch.from_numpy(logp_buf.reshape(-1))
        b_adv = torch.from_numpy(adv_buf.reshape(-1))
        b_ret = torch.from_numpy(returns_buf.reshape(-1))

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        dataset_size = batch_transitions
        minibatch_size = 1024
        indices = np.arange(dataset_size)

        for ppo_epoch in range(3):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, minibatch_size):
                end = min(start + minibatch_size, dataset_size)
                mb_idx = indices[start:end]

                _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb_idx], b_act[mb_idx])
                log_ratio = new_logp - b_logp[mb_idx]
                ratio = torch.exp(log_ratio)

                surr1 = ratio * b_adv[mb_idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[mb_idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                val_loss = 0.5 * ((new_val.squeeze(-1) - b_ret[mb_idx]) ** 2).mean()
                loss = policy_loss + 0.5 * val_loss - entropy_coef * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()

        # 4. Periodic Fast Validation Checkpoint
        if global_step >= next_eval_step or update == n_updates:
            next_eval_step += eval_freq_steps
            val_reward = evaluate_on_scenarios(model, val_scenarios, discrete_mode=discrete_mode, hfqr_weight=hfqr_weight)
            mean_train_rew = float(rew_buf.mean())

            learning_curve.append({
                "step": global_step,
                "update": update,
                "train_step_reward": mean_train_rew,
                "val_episode_reward": val_reward,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            })

            is_best = val_reward > best_val_reward
            if is_best:
                best_val_reward = val_reward
                torch.save(model.state_dict(), best_checkpoint_path)

            print(f"  Step {global_step:>9,} | Train Step Rew: {mean_train_rew:+.3f} | Val Rew: {val_reward:+.2f} {'[BEST SAVED]' if is_best else ''}")

    total_time = time.perf_counter() - t_start
    print(f"[{variant_name} | Seed {seed}] Complete in {total_time:.2f} s ({global_step / total_time:,.0f} steps/sec). Best Val Rew: {best_val_reward:.2f}")

    return {
        "variant": variant_name,
        "seed": seed,
        "best_val_reward": best_val_reward,
        "checkpoint_path": best_checkpoint_path,
        "learning_curve": learning_curve,
    }


def _worker_seed_task(args):
    """Worker task for parallel seed training."""
    train_scenarios, val_scenarios, variant_name, discrete_mode, hfqr_weight, seed, timesteps = args
    return train_ppo_agent(
        train_scenarios=train_scenarios,
        val_scenarios=val_scenarios,
        variant_name=variant_name,
        discrete_mode=discrete_mode,
        hfqr_weight=hfqr_weight,
        seed=seed,
        total_timesteps=timesteps,
    )


# -------------------------------------------------------------------------
# Training Orchestrator
# -------------------------------------------------------------------------

def run_all_training_experiments():
    print("=" * 95)
    print("DECENWATCH RL CONTROLLER PARALLEL TRAINING SUITE (PPO)")
    print("=" * 95)

    specs = generate_specs_v2(n_per_type=40, epochs=60, N=20)
    train_specs = [s for s in specs if s.attack_type in TRAIN_ATTACKS]

    print(f"Loading {len(train_specs)} TRAIN scenario caches into memory...")
    all_train_scenarios = [load_cache_v2(s) for s in train_specs]

    fit_scenarios = []
    val_scenarios = []
    for sc in all_train_scenarios:
        seed = sc["scenario_spec"]["seed"]
        local_idx = (seed - 1000) % 40
        if local_idx < 32:
            fit_scenarios.append(sc)
        else:
            val_scenarios.append(sc)

    print(f"Dataset Split: {len(fit_scenarios)} Fit Scenarios (80%) | {len(val_scenarios)} Validation Scenarios (20%)")
    print(f"Held-Out Attacks (collusion, onoff) and Held-Out Seeds strictly excluded.")

    seeds = [42, 43, 44, 45, 46]
    timesteps = 2_000_000
    n_workers = min(3, os.cpu_count() or 2)
    all_results = {}

    experiments = [
        ("discrete_hfqr2", True, 2.0, "EXPERIMENT 1: Discrete PPO (w_HFQR = 2.0) across 5 Seeds"),
        ("discrete_hfqr20", True, 20.0, "EXPERIMENT 2: Discrete PPO (w_HFQR = 20.0, High FP Penalty) across 5 Seeds"),
        ("continuous_hfqr2", False, 2.0, "EXPERIMENT 3: Continuous PPO (w_HFQR = 2.0) across 5 Seeds"),
    ]

    for variant_name, discrete_mode, hfqr_w, title in experiments:
        print("\n" + "=" * 95)
        print(title)
        print(f"Launching 5 seeds with {n_workers} parallel workers...")
        print("=" * 95)

        task_args = [
            (fit_scenarios, val_scenarios, variant_name, discrete_mode, hfqr_w, s, timesteps)
            for s in seeds
        ]

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            res_list = list(executor.map(_worker_seed_task, task_args))

        all_results[variant_name] = res_list

    curves_path = os.path.join(ARTIFACTS_DIR, "training_results.json")
    with open(curves_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 95)
    print(f"ALL 15 TRAINING RUNS COMPLETED! Results saved to: {curves_path}")
    print("=" * 95)


if __name__ == "__main__":
    run_all_training_experiments()
