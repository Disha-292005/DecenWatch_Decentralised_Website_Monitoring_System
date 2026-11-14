"""
rl/env_v2.py

Pure NumPy vectorized replay Gymnasium environment for DecenWatch RL controller (v2).
Replays pre-computed scenario telemetry at > 50,000 steps/second with zero engine overhead.

Key Updates in v2:
1. Containment is undefined (np.nan, excluded from reward and averages) when a scenario has
   no malicious nodes (e.g. honest_only and flaky). HFQR is reported separately for those.
2. Threshold clamp widened to +-0.20 around defaults:
   - T_F in [0.00, 0.40] (default 0.20 +- 0.20)
   - T_S in [0.18, 0.58] (default 0.38 +- 0.20)
   - T_H in [0.40, 0.80] (default 0.60 +- 0.20)
   Alpha range [0.05, 0.50] and per-epoch rate limits (0.05 for alpha, 0.03 for thresholds) unchanged.
3. Preserves the 19-dimensional observation vector (strictly label-free, clock-free, graph-free).
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np

# Gymnasium compatibility wrapper
try:
    import gymnasium as gym
    from gymnasium import spaces
    ENV_BASE = gym.Env
except ImportError:
    class DummySpaces:
        class Box:
            def __init__(self, low, high, shape=None, dtype=np.float32):
                self.low = np.array(low, dtype=dtype)
                self.high = np.array(high, dtype=dtype)
                self.shape = shape or self.low.shape
                self.dtype = dtype
        class Discrete:
            def __init__(self, n):
                self.n = n
    spaces = DummySpaces()
    ENV_BASE = object

from .attacks_v2 import ScenarioSpec
from .cache_v2 import load_cache_v2, DEFAULT_CACHE_V2_DIR

# Default config thresholds (file: node_service/src/ml_consensus_engine.py:152-154)
DEFAULT_HEALTHY_T = 0.60
DEFAULT_SUSPICIOUS_T = 0.38
DEFAULT_FAULTY_T = 0.20
DEFAULT_ALPHA = 0.30

# Widened threshold clamps (+-0.20 around defaults)
CLAMP_T_F_MIN = 0.00
CLAMP_T_F_MAX = 0.40
CLAMP_T_S_MIN = 0.18
CLAMP_T_S_MAX = 0.58
CLAMP_T_H_MIN = 0.40
CLAMP_T_H_MAX = 0.80

ALPHA_MIN = 0.05
ALPHA_MAX = 0.50

MAX_ALPHA_STEP = 0.05
MAX_THRESHOLD_STEP = 0.03

# 10 Preset Discrete Profiles adapted to widened ranges
DISCRETE_PROFILES_V2 = [
    {"name": "DEFAULT",           "alpha": 0.30, "T_H": 0.60, "T_S": 0.38, "T_F": 0.20},
    {"name": "CONSERVATIVE",      "alpha": 0.10, "T_H": 0.55, "T_S": 0.32, "T_F": 0.15},
    {"name": "AGGRESSIVE",        "alpha": 0.45, "T_H": 0.68, "T_S": 0.45, "T_F": 0.28},
    {"name": "DRIFT_HUNTING",     "alpha": 0.35, "T_H": 0.65, "T_S": 0.42, "T_F": 0.25},
    {"name": "FAST_RESPONSE",     "alpha": 0.50, "T_H": 0.62, "T_S": 0.40, "T_F": 0.22},
    {"name": "SLOW_SMOOTH",       "alpha": 0.05, "T_H": 0.58, "T_S": 0.35, "T_F": 0.18},
    {"name": "HIGH_THRESHOLDS",   "alpha": 0.25, "T_H": 0.75, "T_S": 0.52, "T_F": 0.32},
    {"name": "LOW_THRESHOLDS",    "alpha": 0.25, "T_H": 0.45, "T_S": 0.25, "T_F": 0.08},
    {"name": "WIDE_MONITORING",   "alpha": 0.30, "T_H": 0.72, "T_S": 0.28, "T_F": 0.12},
    {"name": "NARROW_MONITORING", "alpha": 0.30, "T_H": 0.52, "T_S": 0.46, "T_F": 0.28},
]

# Configurable reward weights
DEFAULT_REWARD_WEIGHTS = {
    "containment": 1.0,
    "honest_false_quarantine": 2.0,
    "tier_churn": 0.1,
    "action_smoothness": 0.05,
}


class DecenWatchEnvV2(ENV_BASE):
    """
    Gymnasium Environment (v2) for Adaptive Decentralized Monitoring Consensus.
    Replays pre-computed scenario telemetry via vectorized NumPy operations at > 50k steps/sec.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario_data: Optional[Dict[str, Any]] = None,
        spec_or_hash: Optional[Union[ScenarioSpec, str]] = None,
        cache_dir: Optional[str] = None,
        discrete_mode: bool = False,
        reward_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.discrete_mode = discrete_mode
        self.reward_weights = dict(DEFAULT_REWARD_WEIGHTS)
        if reward_weights:
            self.reward_weights.update(reward_weights)

        # Action Space
        if self.discrete_mode:
            self.action_space = spaces.Discrete(len(DISCRETE_PROFILES_V2))
        else:
            # Continuous action: [alpha, T_F, gap1, gap2] where gap1=T_S-T_F, gap2=T_H-T_S
            self.action_space = spaces.Box(
                low=np.array([ALPHA_MIN, CLAMP_T_F_MIN, 0.01, 0.01], dtype=np.float32),
                high=np.array([ALPHA_MAX, CLAMP_T_F_MAX, 0.40, 0.40], dtype=np.float32),
                dtype=np.float32,
            )

        # Observation Space (19 dimensions: strictly label-free, clock-free, graph-free)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32
        )

        # State buffers
        self.current_epoch: int = 0
        self.total_epochs: int = 0
        self.n_nodes: int = 0

        self.ewma_reputations: np.ndarray = np.empty(0, dtype=np.float64)
        self.current_tiers: np.ndarray = np.empty(0, dtype=np.int32)
        self.prev_tiers: np.ndarray = np.empty(0, dtype=np.int32)
        self.epochs_since_tier_change: int = 0

        # Action tracking
        self.current_alpha: float = DEFAULT_ALPHA
        self.current_T_H: float = DEFAULT_HEALTHY_T
        self.current_T_S: float = DEFAULT_SUSPICIOUS_T
        self.current_T_F: float = DEFAULT_FAULTY_T
        self.prev_action_vec: np.ndarray = np.array(
            [DEFAULT_ALPHA, DEFAULT_FAULTY_T, DEFAULT_SUSPICIOUS_T - DEFAULT_FAULTY_T, DEFAULT_HEALTHY_T - DEFAULT_SUSPICIOUS_T],
            dtype=np.float32,
        )

        # Telemetry arrays from scenario
        self.raw_scores: np.ndarray = np.empty(0, dtype=np.float64)
        self.rf_probs: np.ndarray = np.empty(0, dtype=np.float64)
        self.agreement_rates: np.ndarray = np.empty(0, dtype=np.float64)
        self.latency_vars: np.ndarray = np.empty(0, dtype=np.float64)
        self.is_malicious: np.ndarray = np.empty(0, dtype=bool)
        self.attack_onset_epochs: np.ndarray = np.empty(0, dtype=np.int32)
        self.ever_quarantined: np.ndarray = np.empty(0, dtype=bool)
        self.detection_delays: Dict[int, int] = {}

        # Fast execution structures
        self._precomputed_obs: np.ndarray = np.empty(0, dtype=np.float32)
        self._quantile_indices: np.ndarray = np.empty(0, dtype=np.int32)
        self._obs_buf: np.ndarray = np.zeros(19, dtype=np.float32)
        self._active_mal_by_epoch: np.ndarray = np.empty(0, dtype=bool)
        self._n_active_mal: np.ndarray = np.empty(0, dtype=np.int32)
        self._benign_nodes: np.ndarray = np.empty(0, dtype=bool)
        self._n_benign: int = 0
        self.has_malicious: bool = False
        self.total_malicious_count: int = 0

        # Load scenario data if provided
        self.scenario_data = scenario_data
        if self.scenario_data is None and spec_or_hash is not None:
            self.scenario_data = load_cache_v2(spec_or_hash, cache_dir=cache_dir)
        if self.scenario_data is not None:
            self._init_scenario_arrays()

    def _init_scenario_arrays(self) -> None:
        """Initializes and pre-computes static scenario data once."""
        self.raw_scores = np.array(self.scenario_data["raw_scores"], dtype=np.float64)
        self.rf_probs = np.array(self.scenario_data["rf_probs"], dtype=np.float64)
        self.agreement_rates = np.array(self.scenario_data["agreement_rates"], dtype=np.float64)
        self.latency_vars = np.array(self.scenario_data["latency_vars"], dtype=np.float64)
        self.is_malicious = np.array(self.scenario_data["is_malicious"], dtype=bool)
        self.attack_onset_epochs = np.array(self.scenario_data["attack_onset_epochs"], dtype=np.int32)

        self.total_epochs, self.n_nodes = self.raw_scores.shape
        self.total_malicious_count = int(np.sum(self.is_malicious))
        self.has_malicious = (self.total_malicious_count > 0)

        # Precompute static per-epoch telemetry metrics: raw score quantiles across nodes (p10, p25, p50, p75, p90)
        self._precomputed_obs = np.percentile(
            self.raw_scores, [10, 25, 50, 75, 90], axis=1
        ).T.astype(np.float32)

        # Quantile index lookup for EWMA reputation vector
        self._quantile_indices = np.array([
            int(np.clip(round(0.10 * (self.n_nodes - 1)), 0, self.n_nodes - 1)),
            int(np.clip(round(0.25 * (self.n_nodes - 1)), 0, self.n_nodes - 1)),
            int(np.clip(round(0.50 * (self.n_nodes - 1)), 0, self.n_nodes - 1)),
            int(np.clip(round(0.75 * (self.n_nodes - 1)), 0, self.n_nodes - 1)),
            int(np.clip(round(0.90 * (self.n_nodes - 1)), 0, self.n_nodes - 1)),
        ], dtype=np.int32)

        # Buffers for fast execution
        self._sort_buf = np.empty(self.n_nodes, dtype=np.float64)
        self.ewma_reputations = np.ones(self.n_nodes, dtype=np.float64)
        self.current_tiers = np.zeros(self.n_nodes, dtype=np.int32)
        self.prev_tiers = np.zeros(self.n_nodes, dtype=np.int32)
        self.ever_quarantined = np.zeros(self.n_nodes, dtype=bool)

        # Precompute active malicious masks per epoch
        self._active_mal_by_epoch = np.zeros((self.total_epochs, self.n_nodes), dtype=bool)
        self._n_active_mal = np.zeros(self.total_epochs, dtype=np.int32)
        for ep in range(self.total_epochs):
            logical_epoch = ep + 1
            mask = self.is_malicious & (logical_epoch >= self.attack_onset_epochs) & (self.attack_onset_epochs > 0)
            self._active_mal_by_epoch[ep] = mask
            self._n_active_mal[ep] = int(np.sum(mask))

        self._benign_nodes = ~self.is_malicious
        self._n_benign = int(np.sum(self._benign_nodes))

        # Discrete profile action vectors for zero-copy stepping
        self._discrete_action_vecs = [
            np.array([p["alpha"], p["T_F"], p["T_S"] - p["T_F"], p["T_H"] - p["T_S"]], dtype=np.float32)
            for p in DISCRETE_PROFILES_V2
        ]
        self._last_tier_transitions = 0
        self._last_discrete_idx = -1
        self._all_mal_quarantined = False
        self._curr_mean_delay = 0.0
        self.current_action_vec = np.array(
            [DEFAULT_ALPHA, DEFAULT_FAULTY_T, DEFAULT_SUSPICIOUS_T - DEFAULT_FAULTY_T, DEFAULT_HEALTHY_T - DEFAULT_SUSPICIOUS_T],
            dtype=np.float32,
        )

        self._info_dict = {
            "containment": np.nan if not self.has_malicious else 1.0,
            "HFQR": 0.0,
            "tier_churn": 0.0,
            "newly_contained_delays": [],
            "mean_detection_delay": 0.0,
            "active_malicious_count": 0,
            "quarantined_count": 0,
            "alpha": DEFAULT_ALPHA,
            "T_H": DEFAULT_HEALTHY_T,
            "T_S": DEFAULT_SUSPICIOUS_T,
            "T_F": DEFAULT_FAULTY_T,
            "has_malicious": self.has_malicious,
        }

    def set_scenario(self, scenario_data: Dict[str, Any]) -> None:
        """Sets or swaps the cached scenario data."""
        self.scenario_data = scenario_data
        self._init_scenario_arrays()

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Fast in-place reset to epoch 0.
        Initializes reputation priors to 1.0 per ml_consensus_engine.py:794.
        """
        if options and "scenario_data" in options:
            self.set_scenario(options["scenario_data"])

        if self.scenario_data is None:
            raise ValueError("DecenWatchEnvV2: scenario_data must be loaded before reset().")

        self.current_epoch = 0

        # Prior initialization at 1.0 (ml_consensus_engine.py:794)
        self.ewma_reputations.fill(1.0)

        # Initial mitigation policy at prior=1.0 (all nodes initially PRIMARY / tier 0)
        self.current_tiers.fill(0)
        self.prev_tiers.fill(0)
        self.epochs_since_tier_change = 0

        self.current_alpha = DEFAULT_ALPHA
        self.current_T_H = DEFAULT_HEALTHY_T
        self.current_T_S = DEFAULT_SUSPICIOUS_T
        self.current_T_F = DEFAULT_FAULTY_T
        self.current_action_vec = np.array(
            [DEFAULT_ALPHA, DEFAULT_FAULTY_T, DEFAULT_SUSPICIOUS_T - DEFAULT_FAULTY_T, DEFAULT_HEALTHY_T - DEFAULT_SUSPICIOUS_T],
            dtype=np.float32,
        )
        self.prev_action_vec = self.current_action_vec.copy()

        self.ever_quarantined.fill(False)
        self.detection_delays.clear()
        self._last_tier_transitions = 0
        self._last_discrete_idx = -1
        self._all_mal_quarantined = False
        self._curr_mean_delay = 0.0

        obs = self._build_observation(epoch_idx=0)
        return obs, {}

    def _resolve_action(self, action: Union[int, np.ndarray, List[float]]) -> Tuple[float, float, float, float, np.ndarray]:
        """
        Resolves action vector into clamped, rate-limited (alpha, T_H, T_S, T_F)
        with +-0.20 widened threshold clamps.
        """
        if self.discrete_mode:
            idx = int(action) % len(DISCRETE_PROFILES_V2)
            if idx == self._last_discrete_idx and self.current_epoch > 0:
                return self.current_alpha, self.current_T_H, self.current_T_S, self.current_T_F, self.current_action_vec
            self._last_discrete_idx = idx
            prof = DISCRETE_PROFILES_V2[idx]
            target_alpha = prof["alpha"]
            target_T_H = prof["T_H"]
            target_T_S = prof["T_S"]
            target_T_F = prof["T_F"]
            action_vec = self._discrete_action_vecs[idx]
        else:
            act = np.asarray(action, dtype=np.float32).flatten()
            target_alpha = float(act[0])
            raw_T_F = float(act[1])
            gap1 = float(act[2])
            gap2 = float(act[3])

            # Clamping with widened bounds (+-0.20 around defaults)
            target_T_F = CLAMP_T_F_MIN if raw_T_F < CLAMP_T_F_MIN else (CLAMP_T_F_MAX if raw_T_F > CLAMP_T_F_MAX else raw_T_F)
            s_cand = target_T_F + (0.01 if gap1 < 0.01 else gap1)
            target_T_S = CLAMP_T_S_MIN if s_cand < CLAMP_T_S_MIN else (CLAMP_T_S_MAX if s_cand > CLAMP_T_S_MAX else s_cand)
            h_cand = target_T_S + (0.01 if gap2 < 0.01 else gap2)
            target_T_H = CLAMP_T_H_MIN if h_cand < CLAMP_T_H_MIN else (CLAMP_T_H_MAX if h_cand > CLAMP_T_H_MAX else h_cand)
            target_alpha = ALPHA_MIN if target_alpha < ALPHA_MIN else (ALPHA_MAX if target_alpha > ALPHA_MAX else target_alpha)

            action_vec = np.array([target_alpha, target_T_F, gap1, gap2], dtype=np.float32)

        # Rate limiting: max per-epoch change (0.05 for alpha, 0.03 for thresholds)
        if self.current_epoch > 0:
            diff_a = target_alpha - self.current_alpha
            final_alpha = self.current_alpha + (MAX_ALPHA_STEP if diff_a > MAX_ALPHA_STEP else (-MAX_ALPHA_STEP if diff_a < -MAX_ALPHA_STEP else diff_a))

            diff_f = target_T_F - self.current_T_F
            final_T_F = self.current_T_F + (MAX_THRESHOLD_STEP if diff_f > MAX_THRESHOLD_STEP else (-MAX_THRESHOLD_STEP if diff_f < -MAX_THRESHOLD_STEP else diff_f))

            diff_s = target_T_S - self.current_T_S
            final_T_S = self.current_T_S + (MAX_THRESHOLD_STEP if diff_s > MAX_THRESHOLD_STEP else (-MAX_THRESHOLD_STEP if diff_s < -MAX_THRESHOLD_STEP else diff_s))

            diff_h = target_T_H - self.current_T_H
            final_T_H = self.current_T_H + (MAX_THRESHOLD_STEP if diff_h > MAX_THRESHOLD_STEP else (-MAX_THRESHOLD_STEP if diff_h < -MAX_THRESHOLD_STEP else diff_h))
        else:
            final_alpha = target_alpha
            final_T_F = target_T_F
            final_T_S = target_T_S
            final_T_H = target_T_H

        if final_T_S < final_T_F + 0.01:
            final_T_S = final_T_F + 0.01
        if final_T_H < final_T_S + 0.01:
            final_T_H = final_T_S + 0.01

        resolved_action_vec = np.array([final_alpha, final_T_F, final_T_S - final_T_F, final_T_H - final_T_S], dtype=np.float32)
        return final_alpha, final_T_H, final_T_S, final_T_F, resolved_action_vec

    def step(
        self, action: Union[int, np.ndarray, List[float]]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one epoch of consensus replay.
        """
        if self.current_epoch >= self.total_epochs:
            raise RuntimeError("DecenWatchEnvV2: episode has already terminated. Call reset().")

        # 1. Resolve and apply controller action
        alpha, T_H, T_S, T_F, action_vec = self._resolve_action(action)
        self.current_alpha = alpha
        self.current_T_H = T_H
        self.current_T_S = T_S
        self.current_T_F = T_F
        self.current_action_vec = action_vec

        ep_idx = self.current_epoch
        logical_epoch = ep_idx + 1

        # 2. Replicate apply_ewma_smoothing (ml_consensus_engine.py:794-796)
        raw_t = self.raw_scores[ep_idx]
        self.ewma_reputations *= (1.0 - alpha)
        self.ewma_reputations += alpha * raw_t

        # 3. Replicate apply_mitigation_policy (ml_consensus_engine.py:536-544)
        self.prev_tiers[:] = self.current_tiers
        self.current_tiers.fill(0)
        self.current_tiers[self.ewma_reputations <= T_H] = 1
        self.current_tiers[self.ewma_reputations <= T_S] = 2
        self.current_tiers[self.ewma_reputations <= T_F] = 3

        # 4. Churn & tier transitions
        tier_transitions = int(np.count_nonzero(self.current_tiers != self.prev_tiers))
        self._last_tier_transitions = tier_transitions
        tier_churn = float(tier_transitions / self.n_nodes)
        if tier_transitions > 0:
            self.epochs_since_tier_change = 0
        else:
            self.epochs_since_tier_change += 1

        # 5. Security & Availability metrics (Quarantine or Slashed = tier >= 2)
        is_quarantined = (self.current_tiers >= 2)
        active_mal = self._active_mal_by_epoch[ep_idx]
        n_active_mal = self._n_active_mal[ep_idx]

        # Containment is undefined (excluded from reward and averages) when scenario has NO malicious nodes
        containment_reward_term = 0.0
        if not self.has_malicious:
            containment = np.nan
        else:
            if n_active_mal > 0:
                containment = float(np.count_nonzero(is_quarantined & active_mal) / n_active_mal)
                containment_reward_term = self.reward_weights["containment"] * containment
            else:
                containment = np.nan
                containment_reward_term = 0.0

        if self._n_benign > 0:
            hfqr = float(np.count_nonzero(is_quarantined & self._benign_nodes) / self._n_benign)
        else:
            hfqr = 0.0

        # Newly contained malicious detection delay tracking
        newly_contained_delays = []
        if n_active_mal > 0 and not self._all_mal_quarantined:
            new_contained_mask = active_mal & is_quarantined & (~self.ever_quarantined)
            if new_contained_mask.any():
                new_indices = np.where(new_contained_mask)[0]
                self.ever_quarantined[new_indices] = True
                for idx in new_indices:
                    delay = logical_epoch - int(self.attack_onset_epochs[idx])
                    self.detection_delays[idx] = delay
                    newly_contained_delays.append(delay)
                self._curr_mean_delay = float(sum(self.detection_delays.values()) / len(self.detection_delays))
                if len(self.detection_delays) >= self.total_malicious_count:
                    self._all_mal_quarantined = True

        # 6. Reward computation
        w = self.reward_weights
        if action_vec is self.prev_action_vec:
            action_diff_sq = 0.0
        else:
            d0 = float(action_vec[0] - self.prev_action_vec[0])
            d1 = float(action_vec[1] - self.prev_action_vec[1])
            d2 = float(action_vec[2] - self.prev_action_vec[2])
            d3 = float(action_vec[3] - self.prev_action_vec[3])
            action_diff_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
            self.prev_action_vec = action_vec

        reward = float(
            containment_reward_term
            - (w["honest_false_quarantine"] * hfqr)
            - (w["tier_churn"] * tier_churn)
            - (w["action_smoothness"] * action_diff_sq)
        )

        # Advance epoch
        self.current_epoch += 1
        terminated = (self.current_epoch >= self.total_epochs)
        truncated = False

        # 7. Next observation
        obs = self._build_observation(epoch_idx=min(self.current_epoch, self.total_epochs - 1))

        # 8. Info dictionary
        info = self._info_dict
        info["containment"] = containment
        info["HFQR"] = hfqr
        info["tier_churn"] = tier_churn
        info["newly_contained_delays"] = newly_contained_delays
        info["mean_detection_delay"] = self._curr_mean_delay
        info["active_malicious_count"] = int(n_active_mal)
        info["quarantined_count"] = int(np.count_nonzero(is_quarantined))
        info["alpha"] = float(alpha)
        info["T_H"] = float(T_H)
        info["T_S"] = float(T_S)
        info["T_F"] = float(T_F)
        info["has_malicious"] = self.has_malicious

        return obs, reward, terminated, truncated, info

    def _build_observation(self, epoch_idx: int) -> np.ndarray:
        """
        In-place vectorized builder for 19-dimensional observation vector:
        - [0..4]:   raw score quantiles across nodes (p10, p25, p50, p75, p90)
        - [5..9]:   EWMA reputation quantiles across nodes (p10, p25, p50, p75, p90)
        - [10..13]: fraction of nodes in each of the 4 tiers (PRIMARY, MONITORING, QUARANTINE, SLASHED)
        - [14]:     tier churn (fraction of nodes changing tier this epoch)
        - [15..18]: current action (alpha, T_F, gap1, gap2)
        """
        # 0-4: Raw score quantiles across nodes (precomputed in scenario cache)
        self._obs_buf[0:5] = self._precomputed_obs[epoch_idx]

        # 5-9: Fast reputation quantiles via sorted index lookup
        self._sort_buf[:] = self.ewma_reputations
        self._sort_buf.sort()
        self._obs_buf[5:10] = self._sort_buf[self._quantile_indices]

        # 10-13: Tier fractions (PRIMARY, MONITORING, QUARANTINE, SLASHED)
        counts = np.bincount(self.current_tiers, minlength=4)
        inv_n = 1.0 / float(self.n_nodes)
        self._obs_buf[10:14] = counts[:4] * inv_n

        # 14: Tier transitions this epoch
        self._obs_buf[14] = float(self._last_tier_transitions) * inv_n

        # 15-18: Current action (alpha, T_F, gap1, gap2)
        self._obs_buf[15:19] = self.current_action_vec

        return self._obs_buf.copy()

