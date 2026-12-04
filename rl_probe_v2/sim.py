"""
rl_probe_v2/sim.py

Multi-target (100-200 targets) constrained-budget adaptive probing simulator
calibrated from node_service/src/website_monitor.py:
  - WebsiteMonitor.__init__: interval=60, timeout=2, max_retries=3
  - Exponential retry backoff: 2^attempt (1s, 2s) -> confirm_delay=3.0s
  - Discrete interval choices: {15, 30, 60, 120} seconds
  - Heterogeneous target classes: stable, flapping, maintenance_window, degraded, bursty
  - Heavy-tailed outage durations (LogNormal / Pareto)
  - False-failure rates: {0.0, 0.02, 0.10}
  - Total probe budget B per hour across all N targets (B = 60 * N, matching uniform 60s)
  - Fixed 4-term reward:
      reward = -COST_PER_SEC_DELAY * total_delay_per_target
               - MISSED_OUTAGE_PENALTY * missed_per_target
               - FALSE_ALARM_PENALTY * false_alarms_per_target
               - PROBE_COST * total_probes_per_target
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


TARGET_CLASSES = ["stable", "flapping", "maintenance_window", "degraded", "bursty"]
TRAIN_CLASSES = ["stable", "flapping", "maintenance_window", "degraded"]
HELDOUT_CLASS = "bursty"

INTERVAL_CHOICES = [15.0, 30.0, 60.0, 120.0]

# Calibrated from node_service/src/website_monitor.py (timeout=2, max_retries=3, interval=60)
MONITOR_TIMEOUT_S = 2.0
MONITOR_MAX_RETRIES = 3
DEFAULT_INTERVAL_S = 60.0
CONFIRM_DELAY_S = 3.0

# Fixed reward coefficients (no term may be free)
COST_PER_SEC_DELAY = 0.05
MISSED_OUTAGE_PENALTY = 5.0
FALSE_ALARM_PENALTY = 2.0
PROBE_COST = 0.002


@dataclass(frozen=True)
class MultiTargetScenarioSpec:
    seed: int
    n_targets: int
    episode_duration: float = 21600.0   # 6 hours in seconds
    step_duration: float = 300.0        # 5 minutes per control step (72 steps/episode)
    false_fail_p: float = 0.02
    include_heldout_class: bool = False
    budget_per_hour: Optional[float] = None  # Defaults to 60.0 * n_targets

    @property
    def effective_budget(self) -> float:
        return self.budget_per_hour if self.budget_per_hour is not None else 60.0 * self.n_targets


@dataclass
class RewardBreakdown:
    total_reward: float
    r_delay: float
    r_missed: float
    r_false_alarm: float
    r_probe_cost: float
    mean_detection_delay: float
    p95_detection_delay: float
    detected_outages: int
    missed_outages: int
    total_outages: int
    false_alarms: int
    total_probes: int
    probes_per_hour_per_target: float


def compute_reward_breakdown(
    n_targets: int,
    episode_duration: float,
    detection_delays: List[float],
    missed_outages: int,
    total_outages: int,
    false_alarms: int,
    total_probes: int,
) -> RewardBreakdown:
    n = float(max(1, n_targets))
    sum_delay = float(sum(detection_delays))
    r_delay = -COST_PER_SEC_DELAY * (sum_delay / n)
    r_missed = -MISSED_OUTAGE_PENALTY * (float(missed_outages) / n)
    r_false_alarm = -FALSE_ALARM_PENALTY * (float(false_alarms) / n)
    r_probe_cost = -PROBE_COST * (float(total_probes) / n)
    total_reward = r_delay + r_missed + r_false_alarm + r_probe_cost

    mean_delay = float(np.mean(detection_delays)) if detection_delays else 0.0
    p95_delay = float(np.percentile(detection_delays, 95)) if detection_delays else 0.0
    hours = episode_duration / 3600.0
    probes_hr_target = float(total_probes) / (n * max(1e-6, hours))

    return RewardBreakdown(
        total_reward=float(total_reward),
        r_delay=float(r_delay),
        r_missed=float(r_missed),
        r_false_alarm=float(r_false_alarm),
        r_probe_cost=float(r_probe_cost),
        mean_detection_delay=mean_delay,
        p95_detection_delay=p95_delay,
        detected_outages=len(detection_delays),
        missed_outages=int(missed_outages),
        total_outages=int(total_outages),
        false_alarms=int(false_alarms),
        total_probes=int(total_probes),
        probes_per_hour_per_target=probes_hr_target,
    )


def _generate_target_timeline(
    rng: np.random.Generator,
    target_class: str,
    episode_duration: float,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Generate heavy-tailed outage intervals and degraded intervals for one target."""
    T = episode_duration
    outages: List[Tuple[float, float]] = []
    degraded: List[Tuple[float, float]] = []

    if target_class == "stable":
        # Rare heavy-tailed outages
        t = 0.0
        while t < T:
            up_time = rng.exponential(18.0 * 3600.0)
            dur = float(np.clip(rng.lognormal(4.3, 1.1), 15.0, 3600.0))
            s = t + up_time
            e = min(T, s + dur)
            if s < T:
                outages.append((s, e))
            t = e

    elif target_class == "flapping":
        # Frequent short heavy-tailed outages
        t = 0.0
        while t < T:
            up_time = rng.exponential(900.0)
            dur = float(np.clip(rng.lognormal(3.6, 0.7), 15.0, 240.0))
            s = t + up_time
            e = min(T, s + dur)
            if s < T:
                outages.append((s, e))
            t = e

    elif target_class == "maintenance_window":
        # Scheduled outage every 3-4h plus rare unscheduled blip
        period = rng.uniform(10800.0, 14400.0)
        offset = rng.uniform(1800.0, period)
        t = offset
        while t < T:
            dur = rng.uniform(600.0, 1200.0)
            outages.append((t, min(T, t + dur)))
            t += period

    elif target_class == "degraded":
        # Frequent latency degradation + occasional outages
        t = 0.0
        while t < T:
            up_time = rng.uniform(1200.0, 2400.0)
            deg_dur = rng.uniform(300.0, 900.0)
            s = t + up_time
            e = min(T, s + deg_dur)
            if s < T:
                degraded.append((s, e))
            t = e
        t = 0.0
        while t < T:
            up_time = rng.exponential(5.0 * 3600.0)
            dur = float(np.clip(rng.lognormal(4.0, 0.9), 20.0, 1800.0))
            s = t + up_time
            e = min(T, s + dur)
            if s < T:
                outages.append((s, e))
            t = e

    elif target_class == "bursty":
        # Heavy-tailed bursts of short outages (Pareto/LogNormal clusters)
        t = 0.0
        while t < T:
            quiet = rng.exponential(3600.0)
            t += quiet
            if t >= T:
                break
            n_burst = int(rng.integers(2, 6))
            for _ in range(n_burst):
                dur = float(np.clip(rng.lognormal(3.4, 0.8), 15.0, 300.0))
                s = t
                e = min(T, s + dur)
                if s < T:
                    outages.append((s, e))
                t = e + float(rng.uniform(30.0, 180.0))
                if t >= T:
                    break

    return outages, degraded


def _is_in_intervals(t: float, intervals: List[Tuple[float, float]]) -> bool:
    for s, e in intervals:
        if s <= t < e:
            return True
    return False


def enforce_budget(intervals: np.ndarray, budget_per_hour: float, priority_scores: np.ndarray) -> np.ndarray:
    """
    Project discrete intervals {15, 30, 60, 120} so sum(3600 / I_i) <= budget_per_hour.
    Upgrades lowest-priority targets to slower intervals first.
    """
    out = intervals.copy().astype(float)
    cost = float(np.sum(3600.0 / out))
    if cost <= budget_per_hour + 1e-9:
        return out

    # Sort indices ascending by priority (lowest priority backed off first)
    order = np.argsort(priority_scores, kind="mergesort")
    step_up = {15.0: 30.0, 30.0: 60.0, 60.0: 120.0}

    # Iteratively back off lowest-priority targets until within budget
    for _ in range(3):
        for idx in order:
            if cost <= budget_per_hour + 1e-9:
                return out
            cur = float(out[idx])
            if cur in step_up:
                nxt = step_up[cur]
                cost -= (3600.0 / cur - 3600.0 / nxt)
                out[idx] = nxt
    return out


class MultiTargetProbeEnv:
    """
    Step-by-step multi-target probing simulator.
    Each step spans `step_duration` seconds (default 300s).
    Shared state per target (label-free, deterministic across nodes):
      - last_consensus_verdict: 1.0 (UP) or 0.0 (DOWN)
      - failure_ewma: EWMA of recent probe failures in [0, 1]
    """

    def __init__(self, spec: MultiTargetScenarioSpec, ewma_alpha: float = 0.25):
        self.spec = spec
        self.ewma_alpha = ewma_alpha
        self.rng = np.random.default_rng(spec.seed)
        self.n_targets = spec.n_targets
        self.budget = spec.effective_budget

        # Assign heterogeneous target classes
        pool = TARGET_CLASSES if spec.include_heldout_class else TRAIN_CLASSES
        probs = None
        if spec.include_heldout_class:
            # Ensure strong representation of held-out class 'bursty'
            probs = [0.20, 0.20, 0.15, 0.15, 0.30]
        else:
            probs = [0.35, 0.25, 0.20, 0.20]

        self.target_classes: List[str] = list(
            self.rng.choice(pool, size=self.n_targets, p=probs)
        )
        self.outages: List[List[Tuple[float, float]]] = []
        self.degraded: List[List[Tuple[float, float]]] = []
        for tc in self.target_classes:
            o, d = _generate_target_timeline(self.rng, tc, spec.episode_duration)
            self.outages.append(o)
            self.degraded.append(d)

        self.reset()

    def reset(self) -> Dict[str, np.ndarray]:
        self.t = 0.0
        self.step_idx = 0
        self.last_verdict = np.ones(self.n_targets, dtype=np.float32)
        self.failure_ewma = np.zeros(self.n_targets, dtype=np.float32)
        self.probe_counts = np.zeros(self.n_targets, dtype=np.int32)
        self.current_intervals = np.full(self.n_targets, DEFAULT_INTERVAL_S, dtype=np.float32)

        # Track outage detection per target
        self.outage_detected = [set() for _ in range(self.n_targets)]
        self.detection_delays: List[float] = []
        self.false_alarms = 0
        self.total_probes = 0
        self.next_probe_time = np.zeros(self.n_targets, dtype=np.float64)
        return self._get_obs()

    def _get_obs(self) -> Dict[str, np.ndarray]:
        return {
            "last_verdict": self.last_verdict.copy(),
            "failure_ewma": self.failure_ewma.copy(),
            "current_intervals": self.current_intervals.copy(),
            "probe_counts": self.probe_counts.copy(),
        }

    def _probe_single(self, idx: int, t: float) -> bool:
        """Return True if probe observes failure (DOWN), False if UP."""
        in_outage = _is_in_intervals(t, self.outages[idx])
        if in_outage:
            return True
        # False failure with probability false_fail_p (higher slightly when degraded)
        p_ff = self.spec.false_fail_p
        if _is_in_intervals(t, self.degraded[idx]):
            p_ff = min(1.0, p_ff + 0.02)
        return bool(self.rng.random() < p_ff)

    def step(
        self,
        intervals: np.ndarray,
        confirm_probes: int = 1,
        enforce_budget_flag: bool = True,
        return_per_target_reward: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], RewardBreakdown, bool, Dict]:
        """Advance simulation by `step_duration` seconds."""
        if enforce_budget_flag:
            intervals = enforce_budget(intervals, self.budget, self.failure_ewma)
        self.current_intervals = intervals.astype(np.float32)

        step_end = min(self.spec.episode_duration, self.t + self.spec.step_duration)
        step_delays: List[float] = []
        step_false_alarms = 0
        step_probes = 0
        target_rewards = np.zeros(self.n_targets, dtype=np.float32) if return_per_target_reward else None

        for i in range(self.n_targets):
            iv = float(intervals[i])
            tp = float(self.next_probe_time[i])
            if tp < self.t:
                tp = self.t

            t_probes = 0
            t_delay = 0.0
            t_fa = 0

            while tp < step_end:
                step_probes += 1
                t_probes += 1
                self.probe_counts[i] += 1
                failed = self._probe_single(i, tp)

                if failed:
                    confirmed = True
                    confirm_t = tp
                    for c in range(confirm_probes):
                        confirm_t += CONFIRM_DELAY_S
                        if confirm_t >= self.spec.episode_duration:
                            confirmed = False
                            break
                        step_probes += 1
                        t_probes += 1
                        self.probe_counts[i] += 1
                        if not self._probe_single(i, confirm_t):
                            confirmed = False
                            break

                    self.failure_ewma[i] = (
                        self.ewma_alpha * 1.0 + (1.0 - self.ewma_alpha) * self.failure_ewma[i]
                    )

                    if confirmed:
                        self.last_verdict[i] = 0.0
                        # Check if actually in an outage at confirm_t
                        matched_outage = None
                        for oi, (os_t, oe_t) in enumerate(self.outages[i]):
                            if os_t <= confirm_t < oe_t:
                                matched_outage = (oi, os_t)
                                break
                        if matched_outage is not None:
                            oi, os_t = matched_outage
                            if oi not in self.outage_detected[i]:
                                self.outage_detected[i].add(oi)
                                delay = max(0.0, confirm_t - os_t)
                                step_delays.append(delay)
                                t_delay += delay
                                self.detection_delays.append(delay)
                        else:
                            step_false_alarms += 1
                            t_fa += 1
                            self.false_alarms += 1
                    else:
                        self.last_verdict[i] = 1.0
                else:
                    self.failure_ewma[i] = (
                        self.ewma_alpha * 0.0 + (1.0 - self.ewma_alpha) * self.failure_ewma[i]
                    )
                    self.last_verdict[i] = 1.0

                tp += iv
            self.next_probe_time[i] = tp
            if return_per_target_reward:
                target_rewards[i] = (
                    -COST_PER_SEC_DELAY * t_delay
                    - FALSE_ALARM_PENALTY * t_fa
                    - PROBE_COST * t_probes
                )

        self.total_probes += step_probes
        self.t = step_end
        self.step_idx += 1
        done = self.t >= self.spec.episode_duration - 1e-9

        # Missed outages only finalized at episode end
        missed = 0
        total_out = 0
        if done:
            for i in range(self.n_targets):
                total_out += len(self.outages[i])
                t_missed = len(self.outages[i]) - len(self.outage_detected[i])
                missed += t_missed
                if return_per_target_reward:
                    target_rewards[i] -= MISSED_OUTAGE_PENALTY * t_missed

        step_rb = compute_reward_breakdown(
            n_targets=self.n_targets,
            episode_duration=self.spec.step_duration,
            detection_delays=step_delays,
            missed_outages=missed,
            total_outages=total_out,
            false_alarms=step_false_alarms,
            total_probes=step_probes,
        )

        info = {}
        if return_per_target_reward:
            info["per_target_reward"] = target_rewards
        if done:
            info["episode_metrics"] = compute_reward_breakdown(
                n_targets=self.n_targets,
                episode_duration=self.spec.episode_duration,
                detection_delays=self.detection_delays,
                missed_outages=missed,
                total_outages=total_out,
                false_alarms=self.false_alarms,
                total_probes=self.total_probes,
            )

        return self._get_obs(), step_rb, done, info


def build_split_specs(split: str) -> List[MultiTargetScenarioSpec]:
    """Deterministic scenario splits for TRAIN, VAL, and HELDOUT."""
    specs: List[MultiTargetScenarioSpec] = []
    if split == "TRAIN":
        seeds = range(1000, 1080)  # 80 scenarios
        for s in seeds:
            rng = np.random.default_rng(s)
            n_t = int(rng.integers(100, 201))
            ff = 0.0 if (s % 2 == 0) else 0.02
            specs.append(MultiTargetScenarioSpec(seed=s, n_targets=n_t, false_fail_p=ff, include_heldout_class=False))
    elif split == "VAL":
        seeds = range(1500, 1540)  # 40 scenarios
        for s in seeds:
            rng = np.random.default_rng(s)
            n_t = int(rng.integers(100, 201))
            ff = 0.0 if (s % 2 == 0) else 0.02
            specs.append(MultiTargetScenarioSpec(seed=s, n_targets=n_t, false_fail_p=ff, include_heldout_class=False))
    elif split == "HELDOUT":
        seeds = range(2000, 2060)  # 60 scenarios (includes held-out class 'bursty' & ff=0.10)
        for idx, s in enumerate(seeds):
            rng = np.random.default_rng(s)
            n_t = int(rng.integers(100, 201))
            # Mix held-out class and held-out false_fail_p=0.10
            ff = [0.0, 0.02, 0.10][idx % 3]
            specs.append(MultiTargetScenarioSpec(seed=s, n_targets=n_t, false_fail_p=ff, include_heldout_class=True))
    else:
        raise ValueError(f"Unknown split: {split}")
    return specs
