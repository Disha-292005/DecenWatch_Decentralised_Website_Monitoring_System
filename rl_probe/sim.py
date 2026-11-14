"""
rl_probe/sim.py

Target availability and adaptive probing simulator calibrated against
`node_service/src/website_monitor.py`.

Grounding from codebase:
- `WebsiteMonitor.__init__` (website_monitor.py:131-141):
  * Default interval: 60s
  * Default timeout: 2s (aiohttp ClientTimeout)
  * Max retries: 3 attempts with exponential backoff 2^attempt (lines 413, 437, 444)
  * Probe checks: DNS, HTTP, SSL (lines 207-225)
  * Canonical failure logic: lines 317-334
- `MonitoringScheduler` (website_monitor.py:666-742):
  * Global flat interval across all targets (default 60s, line 669, 737)
  * No per-target state, no adaptive backoff, no confirmation probe policy
- Epoch alignment:
  * Signed reports stamped with current_epoch = int(time.time() // 60) (lines 115, 522)

Simulator Features:
- Seeded, deterministic, pure Python/NumPy, no network/wall-clock
- 5 Target classes: stable, flapping, maintenance_window, degraded, bursty
- Heavy-tailed outage duration distribution (Log-Normal / Pareto)
- False-failure rates: {0.0, 0.02, 0.10}
- Discrete intervals: {15, 30, 60, 120} seconds
- Confirmation probe policy upon failure
- Metrics: mean and p95 detection delay, probes per hour, false outages, missed outages
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Set
import numpy as np


TARGET_CLASSES = ["stable", "flapping", "maintenance_window", "degraded", "bursty"]
INTERVAL_CHOICES = [15.0, 30.0, 60.0, 120.0]


@dataclass(frozen=True)
class ProbeScenarioSpec:
    target_class: str = "stable"             # in TARGET_CLASSES
    false_fail_p: float = 0.02               # in {0.0, 0.02, 0.10}
    episode_duration: float = 86400.0        # 24 hours in seconds
    confirm_delay: float = 3.0               # Delay before confirmation probe
    seed: int = 42


@dataclass(frozen=True)
class ProbeMetrics:
    mean_detection_delay: float              # Mean delay in seconds to detect outages
    p95_detection_delay: float               # 95th percentile delay in seconds
    probes_per_hour: float                   # Probing rate per hour
    false_outage_declarations: int           # Count of false outage alarms
    missed_short_outages: int                # Count of true outages completely missed
    total_outages: int                       # Total true outages occurred
    detected_outages: int                    # Outages successfully detected


class TargetAvailabilitySimulator:
    """
    Simulates target uptime/downtime timeline and probe responses.
    """

    def __init__(self, spec: ProbeScenarioSpec):
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed)
        self.outages, self.degraded_periods = self._generate_timeline()

    def _generate_timeline(self) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """Generate ground-truth outage and latency degradation intervals."""
        rng = self.rng
        T = self.spec.episode_duration
        outages: List[Tuple[float, float]] = []
        degraded: List[Tuple[float, float]] = []
        tc = self.spec.target_class

        if tc == "stable":
            # Rare outages: mean time between outages ~36 hours (0 to 1 outage per 24h)
            t = 0.0
            while t < T:
                up_time = rng.exponential(36.0 * 3600.0)
                # Heavy-tailed outage duration: LogNormal(4.5, 1.0) clamped to [15, 3600]s
                dur = float(np.clip(rng.lognormal(4.5, 1.0), 15.0, 3600.0))
                s = t + up_time
                e = min(T, s + dur)
                if s < T:
                    outages.append((s, e))
                t = e

        elif tc == "flapping":
            # Frequent short repeated outages: up 10-25 min, down 15-180s
            t = 0.0
            while t < T:
                up_time = rng.exponential(1200.0)
                dur = float(np.clip(rng.lognormal(3.5, 0.6), 15.0, 180.0))
                s = t + up_time
                e = min(T, s + dur)
                if s < T:
                    outages.append((s, e))
                t = e

        elif tc == "maintenance_window":
            # Scheduled outages every 6 hours, lasting 15-30 minutes (900-1800s)
            t = 6.0 * 3600.0
            while t < T:
                dur = rng.uniform(900.0, 1800.0)
                outages.append((t, min(T, t + dur)))
                t += 6.0 * 3600.0

        elif tc == "degraded":
            # Rare outages, but frequent latency degradation periods (800-2500ms)
            t = 0.0
            while t < T:
                normal_time = rng.uniform(1800.0, 3600.0)
                deg_time = rng.uniform(300.0, 900.0)
                s = t + normal_time
                e = min(T, s + deg_time)
                if s < T:
                    degraded.append((s, e))
                t = e
            # 1 rare outage
            out_s = rng.uniform(15000.0, 65000.0)
            dur = float(np.clip(rng.lognormal(4.0, 0.8), 30.0, 600.0))
            outages.append((out_s, min(T, out_s + dur)))

        elif tc == "bursty":
            # Outage clusters: quiet periods followed by bursts of 3-6 outages
            t = 0.0
            while t < T:
                quiet_time = rng.exponential(7.0 * 3600.0)
                t += quiet_time
                if t >= T:
                    break
                n_bursts = rng.integers(3, 7)
                for _ in range(n_bursts):
                    dur = float(np.clip(rng.lognormal(3.8, 0.6), 20.0, 300.0))
                    e = min(T, t + dur)
                    outages.append((t, e))
                    t = e + rng.uniform(60.0, 240.0)
                    if t >= T:
                        break
        else:
            raise ValueError(f"Unknown target class '{tc}'")

        return outages, degraded

    def _is_down(self, t: float) -> Tuple[bool, Optional[Tuple[float, float]]]:
        """Check if target is in an outage at timestamp t."""
        for s, e in self.outages:
            if s <= t <= e:
                return True, (s, e)
        return False, None

    def _is_degraded(self, t: float) -> bool:
        """Check if target is experiencing latency degradation at timestamp t."""
        for s, e in self.degraded_periods:
            if s <= t <= e:
                return True
        return False

    def probe(self, t: float) -> Tuple[bool, float]:
        """
        Execute a single probe at time t.
        Returns: (is_up, response_latency_ms)
        """
        down, _ = self._is_down(t)
        if down:
            return False, -1.0

        # Target is UP: test for false failure (noise / packet drop)
        if self.spec.false_fail_p > 0.0 and self.rng.random() < self.spec.false_fail_p:
            return False, -1.0

        # Successful probe: sample response latency
        if self._is_degraded(t):
            lat = self.rng.uniform(800.0, 2500.0)
        else:
            lat = self.rng.uniform(40.0, 90.0)
        return True, lat

    def run_strategy(self, strategy: str = "aimd", fixed_interval: float = 60.0) -> ProbeMetrics:
        """
        Execute probing strategy across the episode.

        Strategies:
        - 'fixed_15': Probes every 15s
        - 'fixed_30': Probes every 30s
        - 'fixed_60': Probes every 60s (current default in website_monitor.py:131)
        - 'fixed_120': Probes every 120s
        - 'aimd': Halves interval on failure or latency spike (>=500ms),
                  multiplies by 1.25 toward cap (120s) when stable.
        """
        T = self.spec.episode_duration
        confirm_delay = self.spec.confirm_delay

        if strategy.startswith("fixed_"):
            interval = float(strategy.split("_")[1])
            is_aimd = False
        elif strategy == "fixed":
            interval = float(fixed_interval)
            is_aimd = False
        elif strategy == "aimd":
            interval = 60.0  # Initial interval for AIMD
            is_aimd = True
        else:
            raise ValueError(f"Unknown strategy '{strategy}'")

        t = 0.0
        probes = 0
        false_outages = 0
        detected_outages: Set[Tuple[float, float]] = set()
        outage_delays: List[float] = []
        is_declared_down = False

        while t < T:
            probes += 1
            is_up, lat = self.probe(t)

            if is_up:
                if is_declared_down:
                    is_declared_down = False  # Target recovered

                if is_aimd:
                    if lat >= 500.0:  # Latency degradation detected -> escalate
                        interval = max(15.0, interval * 0.5)
                    else:  # Stable and healthy -> relax
                        interval = min(120.0, interval * 1.25)

                t += 15.0 if is_declared_down else interval

            else:  # Probe failed
                if is_declared_down:
                    # Target is already known down, continue probing at 15s recovery interval
                    t += 15.0
                else:
                    # CONFIRMATION PROBE POLICY:
                    # Avoid false alarms from single noise drops by issuing confirmation probe
                    t_confirm = t + confirm_delay
                    if t_confirm >= T:
                        break

                    probes += 1
                    conf_up, conf_lat = self.probe(t_confirm)

                    if not conf_up:
                        # Outage confirmed by two consecutive failures
                        is_declared_down = True
                        down, outage_span = self._is_down(t_confirm)

                        if down and outage_span is not None:
                            # True outage detection
                            if outage_span not in detected_outages:
                                detected_outages.add(outage_span)
                                delay = t_confirm - outage_span[0]
                                outage_delays.append(delay)
                        else:
                            # False outage declaration caused by dual noise drops
                            false_outages += 1

                        if is_aimd:
                            interval = 15.0  # Reset to highest monitoring frequency

                        t = t_confirm + 15.0
                    else:
                        # Confirmation succeeded: transient glitch filtered out
                        if is_aimd:
                            interval = max(15.0, interval * 0.5)
                        t = t_confirm + interval

        # Evaluate missed outages: true outages that ended without being declared
        missed = 0
        for s, e in self.outages:
            if (s, e) not in detected_outages:
                missed += 1
                # Penalize missed outage with its full duration
                outage_delays.append(e - s)

        mean_delay = float(np.mean(outage_delays)) if outage_delays else 0.0
        p95_delay = float(np.percentile(outage_delays, 95)) if outage_delays else 0.0
        probes_per_hr = probes / (T / 3600.0)

        return ProbeMetrics(
            mean_detection_delay=mean_delay,
            p95_detection_delay=p95_delay,
            probes_per_hour=probes_per_hr,
            false_outage_declarations=false_outages,
            missed_short_outages=missed,
            total_outages=len(self.outages),
            detected_outages=len(detected_outages),
        )


if __name__ == "__main__":
    for tc in TARGET_CLASSES:
        spec = ProbeScenarioSpec(target_class=tc, seed=42)
        sim = TargetAvailabilitySimulator(spec)
        res_aimd = sim.run_strategy("aimd")
        res_60 = sim.run_strategy("fixed_60")
        print(f"[{tc:18s}] AIMD: Delay={res_aimd.mean_detection_delay:5.1f}s, Probes/hr={res_aimd.probes_per_hour:5.1f}, False={res_aimd.false_outage_declarations}, Missed={res_aimd.missed_short_outages}/{res_aimd.total_outages}")
        print(f"[{tc:18s}] FX60: Delay={res_60.mean_detection_delay:5.1f}s, Probes/hr={res_60.probes_per_hour:5.1f}, False={res_60.false_outage_declarations}, Missed={res_60.missed_short_outages}/{res_60.total_outages}")

