"""
rl_probe_v2/baselines.py

Implements all required baseline policies and the hindsight oracle:
  1. uniform: uniform 60s interval at budget B
  2. best_fixed_per_class: per-target-class fixed intervals tuned on TRAIN only
  3. aimd: AIMD tuned on TRAIN only
  4. volatility_proportional: allocates shorter intervals proportional to failure EWMA
  5. ucb_allocation: UCB-style score = failure_ewma + c * sqrt(ln(N_total) / (n_i + 1))
  6. confirmation_variants: confirm_0, confirm_1, confirm_2
  7. oracle: hindsight best across all baselines + per-scenario class-optimal assignment
"""

from typing import Dict, List, Tuple
import numpy as np

from rl_probe_v2.sim import (
    MultiTargetProbeEnv,
    MultiTargetScenarioSpec,
    RewardBreakdown,
    INTERVAL_CHOICES,
    TARGET_CLASSES,
    enforce_budget,
)


def _quantize_scores_to_intervals(
    scores: np.ndarray,
    budget: float,
    n_targets: int,
) -> np.ndarray:
    """
    Assign {15, 30, 60, 120} by rank/score so high-score targets get shorter intervals
    while respecting budget `sum(3600 / I_i) <= budget`.
    """
    # Start with 60s baseline (exact budget 60*N) and shift budget from lowest-score
    # targets (moved to 120s, freeing 30 probes/hr each) to highest-score targets (15s/30s).
    order_desc = np.argsort(-scores, kind="mergesort")
    intervals = np.full(n_targets, 60.0, dtype=np.float32)

    # Top 15% -> 15s (needs +180/hr each), next 20% -> 30s (+60/hr each)
    # Bottom 55% -> 120s (frees 30/hr each) -> then enforce_budget guarantees <= budget
    n_15 = max(1, int(0.10 * n_targets))
    n_30 = max(1, int(0.20 * n_targets))
    n_120 = int(0.65 * n_targets)

    # Only reallocate if there is actual signal differentiation
    if np.ptp(scores) > 1e-6:
        intervals[order_desc[:n_15]] = 15.0
        intervals[order_desc[n_15 : n_15 + n_30]] = 30.0
        if n_120 > 0:
            intervals[order_desc[-n_120:]] = 120.0

    return enforce_budget(intervals, budget, scores)


class BasePolicy:
    name: str = "base"
    confirm_probes: int = 1

    def reset(self, env: MultiTargetProbeEnv) -> None:
        pass

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        raise NotImplementedError


class UniformPolicy(BasePolicy):
    def __init__(self, confirm_probes: int = 1):
        self.confirm_probes = confirm_probes
        self.name = "uniform" if confirm_probes == 1 else f"uniform_confirm{confirm_probes}"

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        return np.full(env.n_targets, 60.0, dtype=np.float32)


class FixedPerClassPolicy(BasePolicy):
    def __init__(self, class_map: Dict[str, float], confirm_probes: int = 1, name: str = "best_fixed_per_class"):
        self.class_map = class_map
        self.confirm_probes = confirm_probes
        self.name = name

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        raw = np.array([self.class_map.get(tc, 60.0) for tc in env.target_classes], dtype=np.float32)
        # Priority for budget projection: inverse of desired interval
        prio = 1.0 / raw
        return enforce_budget(raw, env.budget, prio)


class AIMDPolicy(BasePolicy):
    def __init__(self, grow_factor: float = 1.5, fail_thresh: float = 0.20, confirm_probes: int = 1):
        self.grow_factor = grow_factor
        self.fail_thresh = fail_thresh
        self.confirm_probes = confirm_probes
        self.name = "aimd"
        self.cur_intervals: np.ndarray = np.array([])

    def reset(self, env: MultiTargetProbeEnv) -> None:
        self.cur_intervals = np.full(env.n_targets, 60.0, dtype=np.float32)

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        ewma = obs["failure_ewma"]
        verdict = obs["last_verdict"]
        for i in range(env.n_targets):
            if verdict[i] < 0.5 or ewma[i] >= self.fail_thresh:
                # Multiplicative decrease
                target_iv = max(15.0, self.cur_intervals[i] * 0.5)
            else:
                # Additive/gradual increase toward 120s
                target_iv = min(120.0, self.cur_intervals[i] * self.grow_factor)
            # Snap to nearest valid choice
            self.cur_intervals[i] = min(INTERVAL_CHOICES, key=lambda c: abs(c - target_iv))
        return enforce_budget(self.cur_intervals, env.budget, ewma)


class VolatilityProportionalPolicy(BasePolicy):
    def __init__(self, confirm_probes: int = 1):
        self.confirm_probes = confirm_probes
        self.name = "volatility_proportional" if confirm_probes == 1 else f"vol_confirm{confirm_probes}"

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        ewma = obs["failure_ewma"]
        return _quantize_scores_to_intervals(ewma, env.budget, env.n_targets)


class UCBAllocationPolicy(BasePolicy):
    def __init__(self, c_ucb: float = 0.25, confirm_probes: int = 1):
        self.c_ucb = c_ucb
        self.confirm_probes = confirm_probes
        self.name = "ucb_allocation"

    def act(self, obs: Dict[str, np.ndarray], env: MultiTargetProbeEnv) -> np.ndarray:
        ewma = obs["failure_ewma"]
        counts = obs["probe_counts"].astype(np.float32)
        total = float(np.sum(counts)) + 1.0
        ucb = ewma + self.c_ucb * np.sqrt(np.log(total + 1.0) / (counts + 1.0))
        return _quantize_scores_to_intervals(ucb, env.budget, env.n_targets)


def evaluate_policy_on_spec(policy: BasePolicy, spec: MultiTargetScenarioSpec) -> RewardBreakdown:
    env = MultiTargetProbeEnv(spec)
    obs = env.reset()
    policy.reset(env)
    done = False
    info = {}
    while not done:
        iv = policy.act(obs, env)
        obs, _, done, info = env.step(iv, confirm_probes=policy.confirm_probes, enforce_budget_flag=True)
    return info["episode_metrics"]


def tune_baselines_on_train(train_specs: List[MultiTargetScenarioSpec]) -> Tuple[Dict[str, float], Tuple[float, float]]:
    """
    Tune best_fixed_per_class and AIMD hyperparameters strictly on TRAIN split.
    """
    # Candidate class maps (prioritizing flapping/bursty/degraded over stable)
    candidate_maps = [
        {"stable": 120.0, "flapping": 15.0, "maintenance_window": 60.0, "degraded": 30.0, "bursty": 15.0},
        {"stable": 120.0, "flapping": 15.0, "maintenance_window": 30.0, "degraded": 60.0, "bursty": 15.0},
        {"stable": 60.0,  "flapping": 15.0, "maintenance_window": 60.0, "degraded": 60.0, "bursty": 15.0},
        {"stable": 120.0, "flapping": 30.0, "maintenance_window": 60.0, "degraded": 30.0, "bursty": 30.0},
        {"stable": 60.0,  "flapping": 30.0, "maintenance_window": 60.0, "degraded": 60.0, "bursty": 30.0},
    ]
    sub_train = train_specs[:20]  # Fast deterministic tuning subset on TRAIN
    best_map = candidate_maps[0]
    best_map_score = -1e18
    for cmap in candidate_maps:
        pol = FixedPerClassPolicy(cmap)
        mean_r = float(np.mean([evaluate_policy_on_spec(pol, sp).total_reward for sp in sub_train]))
        if mean_r > best_map_score:
            best_map_score = mean_r
            best_map = cmap

    # Tune AIMD on TRAIN
    best_aimd = (1.5, 0.20)
    best_aimd_score = -1e18
    for gf in (1.25, 1.5, 2.0):
        for ft in (0.15, 0.25, 0.35):
            pol = AIMDPolicy(grow_factor=gf, fail_thresh=ft)
            mean_r = float(np.mean([evaluate_policy_on_spec(pol, sp).total_reward for sp in sub_train]))
            if mean_r > best_aimd_score:
                best_aimd_score = mean_r
                best_aimd = (gf, ft)

    return best_map, best_aimd


def build_all_baselines(
    best_class_map: Dict[str, float],
    best_aimd_params: Tuple[float, float],
) -> List[BasePolicy]:
    gf, ft = best_aimd_params
    return [
        UniformPolicy(confirm_probes=1),
        FixedPerClassPolicy(best_class_map, confirm_probes=1, name="best_fixed_per_class"),
        AIMDPolicy(grow_factor=gf, fail_thresh=ft, confirm_probes=1),
        VolatilityProportionalPolicy(confirm_probes=1),
        UCBAllocationPolicy(c_ucb=0.25, confirm_probes=1),
        UniformPolicy(confirm_probes=0),
        UniformPolicy(confirm_probes=2),
        VolatilityProportionalPolicy(confirm_probes=0),
        VolatilityProportionalPolicy(confirm_probes=2),
    ]


def evaluate_oracle_on_spec(
    spec: MultiTargetScenarioSpec,
    baselines: List[BasePolicy],
    baseline_results: Dict[str, RewardBreakdown],
) -> Tuple[str, RewardBreakdown]:
    """
    Oracle whose search space includes every baseline plus per-scenario hindsight
    class-interval variants.
    """
    best_name = max(baseline_results.keys(), key=lambda k: baseline_results[k].total_reward)
    best_rb = baseline_results[best_name]

    extra_maps = [
        {"stable": 120.0, "flapping": 15.0, "maintenance_window": 120.0, "degraded": 30.0, "bursty": 15.0},
        {"stable": 120.0, "flapping": 15.0, "maintenance_window": 60.0,  "degraded": 15.0, "bursty": 15.0},
        {"stable": 60.0,  "flapping": 15.0, "maintenance_window": 120.0, "degraded": 30.0, "bursty": 15.0},
    ]
    for idx, cmap in enumerate(extra_maps):
        for cp in (1, 2):
            pol = FixedPerClassPolicy(cmap, confirm_probes=cp, name=f"oracle_class_{idx}_c{cp}")
            rb = evaluate_policy_on_spec(pol, spec)
            if rb.total_reward > best_rb.total_reward:
                best_rb = rb
                best_name = pol.name

    return best_name, best_rb
