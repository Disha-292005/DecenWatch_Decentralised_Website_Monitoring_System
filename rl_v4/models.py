"""
rl_v4/models.py

Actor-Critic Neural Network Architectures for DecenWatch RL Reputation Controller:
- Small 64x64 MLP for low CPU latency (< 0.1 ms inference for shadow mode)
- DiscreteActorCritic: 16 action profiles
- ContinuousActorCritic: 4 continuous bounded control signals (alpha, T_H, T_S, T_F offsets)
"""

import math
from typing import Tuple, Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from rl_v4.env_closed import ACTION_PROFILES, DEFAULT_ALPHA, DEFAULT_HEALTHY_T, DEFAULT_SUSPICIOUS_T, DEFAULT_FAULTY_T

OBS_DIM = 30
NUM_PROFILES = len(ACTION_PROFILES)  # 16


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0):
    """Orthogonal initialization with constant bias for stable PPO training."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class DiscreteActorCritic(nn.Module):
    """
    Two-layer MLP (30 -> 64 -> 64 -> 16 / 1) for discrete profile selection.
    """
    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = NUM_PROFILES):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Critic network
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

        # Actor network
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic(x)
        return action, log_prob, entropy, value

    def act_inference(self, obs: np.ndarray, deterministic: bool = True) -> int:
        """Lightweight single-step inference for closed-loop evaluation or shadow mode."""
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            logits = self.actor(x)
            if deterministic:
                action = torch.argmax(logits, dim=-1).item()
            else:
                dist = Categorical(logits=logits)
                action = dist.sample().item()
        return int(action)


class ContinuousActorCritic(nn.Module):
    """
    Two-layer MLP (30 -> 64 -> 64 -> 4 / 1) for continuous control.
    Outputs mean and log_std for 4 controls:
    [alpha in (0.05, 0.50), off_H in (-0.20, 0.20), off_S in (-0.20, 0.20), off_F in (-0.20, 0.20)]
    """
    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Critic network
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

        # Actor network
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim) - 0.5)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        dist = Normal(action_mean, action_std)

        if action is None:
            action = dist.sample()
        # Sum log probs across the 4 action dimensions
        log_prob = dist.log_prob(action).sum(axis=-1)
        entropy = dist.entropy().sum(axis=-1)
        value = self.critic(x)
        return action, log_prob, entropy, value

    def act_inference(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Lightweight single-step inference for closed-loop evaluation."""
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action_mean = self.actor_mean(x)
            if deterministic:
                raw_act = action_mean.squeeze(0).numpy()
            else:
                action_logstd = self.actor_logstd.expand_as(action_mean)
                dist = Normal(action_mean, torch.exp(action_logstd))
                raw_act = dist.sample().squeeze(0).numpy()

        # Scale raw network output (typically near 0) to environment action bounds
        # alpha in [0.05, 0.50] centered at DEFAULT_ALPHA=0.30
        alpha = float(np.clip(DEFAULT_ALPHA + raw_act[0] * 0.15, 0.05, 0.50))
        # threshold offsets in [-0.20, +0.20]
        off_h = float(np.clip(raw_act[1] * 0.10, -0.20, 0.20))
        off_s = float(np.clip(raw_act[2] * 0.10, -0.20, 0.20))
        off_f = float(np.clip(raw_act[3] * 0.10, -0.20, 0.20))
        return np.array([alpha, off_h, off_s, off_f], dtype=np.float32)
