"""
rl_probe/baselines.py

Evaluates adaptive and fixed probing strategies across target availability classes
(stable, flapping, maintenance-window, degraded, bursty) with TRAIN and HELDOUT splits.

Specifications:
- Strategies:
  * fixed_15, fixed_30, fixed_60, fixed_120
  * AIMD: halve interval after failure or latency spike (>=500ms), grow x1.25 toward cap (120s) while stable
  * best_fixed: best fixed interval per target class, chosen on TRAIN only
  * oracle_static: best fixed interval per scenario instance in hindsight (from {15, 30, 60, 120})
- Reward:
    reward = -detection_delay/60.0 - mu * probes_per_hour - nu * false_outages
  evaluated for mu in {0.01, 0.05} with nu = 1.0
- Splits:
  * Held-out target class: 'bursty'
  * Held-out false-failure level: 0.10
  * TRAIN classes: 'stable', 'flapping', 'maintenance_window', 'degraded'
  * TRAIN false-failure levels: {0.0, 0.02}
  * TRAIN seeds: 101-140 (40 seeds per config)
  * HELDOUT seeds: 201-240 (40 seeds per config)
- Metrics & Gaps:
  * gap(AIMD - best_fixed) with 95% bootstrap CIs
  * gap(oracle - AIMD) with 95% bootstrap CIs
  * Distribution of oracle best fixed interval by class
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from rl_probe.sim import (
    TargetAvailabilitySimulator,
    ProbeScenarioSpec,
    ProbeMetrics,
    TARGET_CLASSES,
    INTERVAL_CHOICES,
)


# Configuration
TRAIN_CLASSES = ["stable", "flapping", "maintenance_window", "degraded"]
HELDOUT_CLASS = "bursty"

TRAIN_FALSE_FAIL = [0.0, 0.02]
HELDOUT_FALSE_FAIL = 0.10

ALL_FALSE_FAIL = [0.0, 0.02, 0.10]

TRAIN_SEEDS = list(range(101, 141))    # 40 seeds
HELDOUT_SEEDS = list(range(201, 241))  # 40 seeds

FIXED_STRATEGIES = ["fixed_15", "fixed_30", "fixed_60", "fixed_120"]

MU_1 = 0.01  # Low probe cost weight (prioritizes detection delay)
MU_2 = 0.05  # High probe cost weight (prioritizes bandwidth conservation)
NU = 1.0     # False alarm penalty


def compute_reward(metrics: ProbeMetrics, mu: float, nu: float = NU) -> float:
    """Compute monitoring reward: -detection_delay/60 - mu*probes_per_hr - nu*false_outages."""
    delay_min = metrics.mean_detection_delay / 60.0
    return float(-delay_min - mu * metrics.probes_per_hour - nu * metrics.false_outage_declarations)


def is_heldout(target_class: str, false_fail_p: float) -> bool:
    """Determine whether scenario configuration belongs to HELDOUT split."""
    return (target_class == HELDOUT_CLASS) or (false_fail_p >= HELDOUT_FALSE_FAIL)


@dataclass
class ScenarioRecord:
    split: str                         # 'TRAIN' or 'HELDOUT'
    target_class: str
    false_fail_p: float
    seed: int
    
    # Raw metrics per strategy
    metrics: Dict[str, ProbeMetrics]
    
    # Rewards for mu_1 and mu_2 per strategy
    rewards_mu1: Dict[str, float]
    rewards_mu2: Dict[str, float]
    
    # Oracle results (best fixed interval in hindsight)
    oracle_strat_mu1: str
    oracle_reward_mu1: float
    oracle_strat_mu2: str
    oracle_reward_mu2: float


def run_scenario(target_class: str, false_fail_p: float, seed: int, split: str) -> ScenarioRecord:
    spec = ProbeScenarioSpec(
        target_class=target_class,
        false_fail_p=false_fail_p,
        episode_duration=86400.0,
        confirm_delay=3.0,
        seed=seed,
    )
    sim = TargetAvailabilitySimulator(spec)
    
    metrics: Dict[str, ProbeMetrics] = {}
    rewards_mu1: Dict[str, float] = {}
    rewards_mu2: Dict[str, float] = {}
    
    # Run fixed strategies
    for strat in FIXED_STRATEGIES:
        m = sim.run_strategy(strat)
        metrics[strat] = m
        rewards_mu1[strat] = compute_reward(m, MU_1, NU)
        rewards_mu2[strat] = compute_reward(m, MU_2, NU)
        
    # Run AIMD heuristic
    m_aimd = sim.run_strategy("aimd")
    metrics["aimd"] = m_aimd
    rewards_mu1["aimd"] = compute_reward(m_aimd, MU_1, NU)
    rewards_mu2["aimd"] = compute_reward(m_aimd, MU_2, NU)
    
    # Oracle static: selects best fixed interval from {15, 30, 60, 120} in hindsight
    best_strat_mu1, best_rew_mu1 = FIXED_STRATEGIES[0], -1e9
    best_strat_mu2, best_rew_mu2 = FIXED_STRATEGIES[0], -1e9
    
    for strat in FIXED_STRATEGIES:
        r1 = rewards_mu1[strat]
        r2 = rewards_mu2[strat]
        if r1 > best_rew_mu1:
            best_rew_mu1 = r1
            best_strat_mu1 = strat
        if r2 > best_rew_mu2:
            best_rew_mu2 = r2
            best_strat_mu2 = strat
            
    return ScenarioRecord(
        split=split,
        target_class=target_class,
        false_fail_p=false_fail_p,
        seed=seed,
        metrics=metrics,
        rewards_mu1=rewards_mu1,
        rewards_mu2=rewards_mu2,
        oracle_strat_mu1=best_strat_mu1,
        oracle_reward_mu1=best_rew_mu1,
        oracle_strat_mu2=best_strat_mu2,
        oracle_reward_mu2=best_rew_mu2,
    )


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
    """Compute bootstrap mean and 95% confidence interval."""
    if len(values) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    mean_val = float(np.mean(values))
    boot_means = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(n_boot)]
    alpha = (1.0 - ci) / 2.0
    low = float(np.percentile(boot_means, alpha * 100))
    high = float(np.percentile(boot_means, (1.0 - alpha) * 100))
    return mean_val, low, high


def run_all_scenarios() -> List[ScenarioRecord]:
    """Execute grid across target classes and false-failure rates."""
    records: List[ScenarioRecord] = []
    
    for tc in TARGET_CLASSES:
        for p in ALL_FALSE_FAIL:
            held = is_heldout(tc, p)
            split = "HELDOUT" if held else "TRAIN"
            seeds = HELDOUT_SEEDS if held else TRAIN_SEEDS
            
            for s in seeds:
                rec = run_scenario(tc, p, s, split)
                records.append(rec)
                
    return records


def analyze_and_report(records: List[ScenarioRecord]):
    """Analyze baseline metrics, select best fixed on TRAIN, compute headroom, print tables."""
    train_recs = [r for r in records if r.split == "TRAIN"]
    heldout_recs = [r for r in records if r.split == "HELDOUT"]
    
    print("\n" + "=" * 95)
    print("ADAPTIVE PROBING EVALUATION: AIMD VS FIXED BASELINES VS ORACLE STATIC")
    print("=" * 95)
    print(f"Total scenario runs: {len(records)} (TRAIN: {len(train_recs)}, HELDOUT: {len(heldout_recs)})")
    
    for mu_val, mu_name, r_attr in [(MU_1, "mu=0.01 (Fast Detection)", "rewards_mu1"), (MU_2, "mu=0.05 (Bandwidth Saving)", "rewards_mu2")]:
        print("\n" + "#" * 95)
        print(f"EVALUATION REGIME: {mu_name}")
        print("#" * 95)
        
        # 1. Best fixed interval per class chosen on TRAIN only
        print("\n[A] Best Fixed Strategy Selection on TRAIN Only:")
        best_fixed_by_class: Dict[str, str] = {}
        for tc in TRAIN_CLASSES:
            class_recs = [r for r in train_recs if r.target_class == tc]
            means = {s: float(np.mean([getattr(r, r_attr)[s] for r in class_recs])) for s in FIXED_STRATEGIES}
            best_s = max(means.keys(), key=lambda k: means[k])
            best_fixed_by_class[tc] = best_s
            print(f"  Target Class '{tc:18s}': " + ", ".join([f"{s}: {means[s]:.3f}" for s in FIXED_STRATEGIES]) + f" => Best: {best_s}")
            
        # Overall best fixed from TRAIN (used for held-out class 'bursty')
        overall_train_means = {s: float(np.mean([getattr(r, r_attr)[s] for r in train_recs])) for s in FIXED_STRATEGIES}
        overall_best_fixed = max(overall_train_means.keys(), key=lambda k: overall_train_means[k])
        best_fixed_by_class[HELDOUT_CLASS] = overall_best_fixed
        print(f"  Overall TRAIN Default (for held-out '{HELDOUT_CLASS}'): {overall_best_fixed} ({overall_train_means[overall_best_fixed]:.3f})")
        
        # 2. Performance Summary Table by Target Class (All Runs)
        print("\n[B] Performance Table by Target Class (Delay, Probes/hr, False Outages, Rewards):")
        print(f"{'Target Class':18s} | {'Strategy':10s} | {'Delay (s)':9s} | {'p95 Delay':9s} | {'Probes/hr':9s} | {'False Out':9s} | {'Missed':6s} | {'Reward':8s}")
        print("-" * 95)
        
        for tc in TARGET_CLASSES:
            tc_recs = [r for r in records if r.target_class == tc]
            for s in FIXED_STRATEGIES + ["aimd"]:
                d_mean = np.mean([r.metrics[s].mean_detection_delay for r in tc_recs])
                d_p95 = np.mean([r.metrics[s].p95_detection_delay for r in tc_recs])
                p_mean = np.mean([r.metrics[s].probes_per_hour for r in tc_recs])
                f_mean = np.mean([r.metrics[s].false_outage_declarations for r in tc_recs])
                m_mean = np.mean([r.metrics[s].missed_short_outages for r in tc_recs])
                rew_mean = np.mean([getattr(r, r_attr)[s] for r in tc_recs])
                print(f"{tc:18s} | {s:10s} | {d_mean:9.1f} | {d_p95:9.1f} | {p_mean:9.1f} | {f_mean:9.2f} | {m_mean:6.1f} | {rew_mean:8.3f}")
            
            # Oracle row
            orc_rew = np.mean([getattr(r, f"oracle_reward_{'mu1' if mu_val==MU_1 else 'mu2'}") for r in tc_recs])
            print(f"{tc:18s} | {'ORACLE':10s} | {'--':9s} | {'--':9s} | {'--':9s} | {'--':9s} | {'--':6s} | {orc_rew:8.3f}")
            print("-" * 95)

        # 3. Headroom Gaps with 95% Bootstrap CIs
        print(f"\n[C] Headroom Analysis ({mu_name}):")
        
        for split_name, subset in [("TRAIN", train_recs), ("HELDOUT", heldout_recs), ("OVERALL", records)]:
            print(f"\n--- Split: {split_name} (Runs = {len(subset)}) ---")
            
            # Gap 1: AIMD - best_fixed
            gaps_aimd_fixed = np.array([
                getattr(r, r_attr)["aimd"] - getattr(r, r_attr)[best_fixed_by_class[r.target_class]]
                for r in subset
            ])
            mean_af, low_af, high_af = bootstrap_ci(gaps_aimd_fixed)
            print(f"  gap(AIMD - best_fixed) : {mean_af:+.4f} [95% CI: {low_af:+.4f}, {high_af:+.4f}]")
            
            # Gap 2: oracle - AIMD
            gaps_orc_aimd = np.array([
                getattr(r, f"oracle_reward_{'mu1' if mu_val==MU_1 else 'mu2'}") - getattr(r, r_attr)["aimd"]
                for r in subset
            ])
            mean_oa, low_oa, high_oa = bootstrap_ci(gaps_orc_aimd)
            print(f"  gap(oracle - AIMD)     : {mean_oa:+.4f} [95% CI: {low_oa:+.4f}, {high_oa:+.4f}]")
            
            # Per-class breakdown of gap(oracle - AIMD)
            print("  Per-Class gap(oracle - AIMD):")
            for tc in TARGET_CLASSES:
                c_subset = [r for r in subset if r.target_class == tc]
                if not c_subset:
                    continue
                c_gaps = np.array([
                    getattr(r, f"oracle_reward_{'mu1' if mu_val==MU_1 else 'mu2'}") - getattr(r, r_attr)["aimd"]
                    for r in c_subset
                ])
                c_m, c_l, c_h = bootstrap_ci(c_gaps)
                print(f"    * {tc:18s}: {c_m:+.4f} [95% CI: {c_l:+.4f}, {c_h:+.4f}]")

        # 4. Distribution of Oracle Best Fixed Interval by Class
        print(f"\n[D] Distribution of Oracle Best Fixed Interval by Target Class ({mu_name}):")
        print(f"{'Target Class':18s} | {'Fixed 15s (%)':13s} | {'Fixed 30s (%)':13s} | {'Fixed 60s (%)':13s} | {'Fixed 120s (%)':14s}")
        print("-" * 75)
        for tc in TARGET_CLASSES:
            tc_recs = [r for r in records if r.target_class == tc]
            strat_attr = f"oracle_strat_{'mu1' if mu_val==MU_1 else 'mu2'}"
            choices = [getattr(r, strat_attr) for r in tc_recs]
            pct_15 = (choices.count("fixed_15") / len(choices)) * 100
            pct_30 = (choices.count("fixed_30") / len(choices)) * 100
            pct_60 = (choices.count("fixed_60") / len(choices)) * 100
            pct_120 = (choices.count("fixed_120") / len(choices)) * 100
            print(f"{tc:18s} | {pct_15:13.1f} | {pct_30:13.1f} | {pct_60:13.1f} | {pct_120:14.1f}")

    # 5. Final Verdict Section
    print("\n" + "=" * 95)
    print("FINAL HEADROOM VERDICT & PROBLEM CLASSIFICATION")
    print("=" * 95)


if __name__ == "__main__":
    records = run_all_scenarios()
    analyze_and_report(records)

