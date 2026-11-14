"""
rl/test_env.py

Rigorous test suite for DecenWatchEnv:
1. Validates exact numerical match against the REAL ML consensus engine
   (setting engine.alpha and engine.HEALTHY_T/SUSPICIOUS_T/FAULTY_T before each epoch)
   across 5 scenarios and 3 distinct action schedules (defaults, alpha=0.05, time-varying).
   Asserts:
   - EWMA reputations match to 1e-9 at every epoch.
   - Mitigation tier assignments match exactly at every epoch.
2. Asserts observation vectors contain no NaN or infinite values.
3. Benchmarks pure NumPy environment throughput (target > 50,000 steps/sec).
"""

import os
import sys
import copy
import time
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

# Ensure root and node_service are on path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

NODE_SERVICE_DIR = os.path.join(REPO_ROOT, "node_service")
if NODE_SERVICE_DIR not in sys.path:
    sys.path.insert(0, NODE_SERVICE_DIR)

from src.ml_consensus_engine import MLConsensusEngine
from rl.attacks import ScenarioSpec, generate_scenario
from rl.cache import build_cache, load_cache, reset_engine_state
from rl.env import (
    DecenWatchEnv,
    DEFAULT_ALPHA,
    DEFAULT_HEALTHY_T,
    DEFAULT_SUSPICIOUS_T,
    DEFAULT_FAULTY_T,
)

TIER_MAP_INDEX_TO_SHARD = {
    0: "PRIMARY",
    1: "MONITORING",
    2: "QUARANTINE",
    3: "SLASHED",
}


def test_fidelity():
    print("=" * 80)
    print("DECENWATCH RL ENVIRONMENT VERIFICATION SUITE")
    print("=" * 80)

    # 5 test scenarios
    scenarios = [
        ScenarioSpec(N=20, epochs=15, attack_type="blatant", malicious_ratio=0.20, flaky_ratio=0.15, seed=5001),
        ScenarioSpec(N=20, epochs=15, attack_type="subtle_drift", malicious_ratio=0.20, flaky_ratio=0.20, seed=5002),
        ScenarioSpec(N=20, epochs=15, attack_type="flapping", malicious_ratio=0.20, flaky_ratio=0.15, seed=5003),
        ScenarioSpec(N=20, epochs=15, attack_type="collusion", malicious_ratio=0.25, flaky_ratio=0.15, seed=5004),
        ScenarioSpec(N=20, epochs=15, attack_type="onoff", malicious_ratio=0.20, flaky_ratio=0.20, seed=5005),
    ]

    # Pre-build caches in float64
    print("[1/3] Building scenario caches for fidelity testing (in float64)...")
    test_engine = MLConsensusEngine(node_id="test_env_worker", alpha=0.30)
    test_engine.save_state = lambda: None

    for sc in scenarios:
        build_cache(sc, engine=test_engine, overwrite=True)

    # 3 Action sequences for 15 epochs:
    # 1. Constant defaults
    sched_defaults = [np.array([0.30, 0.20, 0.18, 0.22], dtype=np.float32)] * 15
    # 2. Constant alpha=0.05
    sched_slow = [np.array([0.05, 0.20, 0.18, 0.22], dtype=np.float32)] * 15
    # 3. Time-varying schedule changing alpha and thresholds every 5 epochs
    sched_varying = []
    for ep in range(1, 16):
        if ep <= 5:
            sched_varying.append(np.array([0.20, 0.18, 0.17, 0.20], dtype=np.float32))
        elif ep <= 10:
            sched_varying.append(np.array([0.25, 0.21, 0.17, 0.22], dtype=np.float32))
        else:
            sched_varying.append(np.array([0.20, 0.18, 0.16, 0.20], dtype=np.float32))

    schedules = [
        ("Constant Defaults (alpha=0.30)", sched_defaults),
        ("Constant Slow (alpha=0.05)", sched_slow),
        ("Time-Varying (3 shifts every 5 eps)", sched_varying),
    ]

    print("\n[2/3] Comparing REAL Engine vs. DecenWatchEnv Replay across 15 tests...")
    all_passed = True
    no_nan_observed = True

    for sc_idx, sc in enumerate(scenarios, 1):
        reports_by_epoch, _ = generate_scenario(sc)
        cached_data = load_cache(sc)
        node_ids = sorted(list(set(
            r.get("node_id") or r.get("node_address") for r in reports_by_epoch[1]
        )))

        print(f"\n--- Scenario {sc_idx}/5: attack={sc.attack_type:<12} (seed={sc.seed}) ---")

        for sched_name, sched in schedules:
            # 1. Run DecenWatchEnv replay
            env = DecenWatchEnv(scenario_data=cached_data, discrete_mode=False)
            obs, _ = env.reset()
            if np.isnan(obs).any() or np.isinf(obs).any():
                no_nan_observed = False

            # 2. Run REAL engine synchronized epoch-by-epoch with env's applied parameters
            reset_engine_state(test_engine)
            real_ewma = np.zeros((sc.epochs, sc.N), dtype=np.float64)
            real_tiers = []
            env_ewma = np.zeros((sc.epochs, sc.N), dtype=np.float64)
            env_tiers = []

            for ep in range(1, sc.epochs + 1):
                raw_action = sched[ep - 1]

                # Step environment
                obs, reward, terminated, truncated, info = env.step(raw_action)
                if np.isnan(obs).any() or np.isinf(obs).any():
                    no_nan_observed = False

                # Pass env's actual resolved active parameters to real engine
                test_engine.alpha = float(env.current_alpha)
                test_engine.HEALTHY_T = float(env.current_T_H)
                test_engine.SUSPICIOUS_T = float(env.current_T_S)
                test_engine.FAULTY_T = float(env.current_T_F)

                ep_reports = copy.deepcopy(reports_by_epoch[ep])
                results = test_engine.process_epoch_consensus(ep, ep_reports)

                # Record real engine values
                ep_real_tiers = []
                for col_idx, nid in enumerate(node_ids):
                    real_ewma[ep - 1, col_idx] = float(results["ewma_reputations"].get(nid, 1.0))
                    mit = results["mitigation_actions"].get(nid, {})
                    ep_real_tiers.append(mit.get("shard", "PRIMARY"))
                real_tiers.append(ep_real_tiers)

                # Record env values
                env_ewma[ep - 1] = env.ewma_reputations
                ep_env_tiers = [TIER_MAP_INDEX_TO_SHARD[t] for t in env.current_tiers]
                env_tiers.append(ep_env_tiers)

            real_tiers = np.array(real_tiers)
            env_tiers = np.array(env_tiers)

            # 3. Assert exact matches
            max_ewma_diff = float(np.max(np.abs(real_ewma - env_ewma)))
            tier_mismatches = int(np.sum(real_tiers != env_tiers))

            ewma_ok = max_ewma_diff < 1e-9
            tiers_ok = (tier_mismatches == 0)
            test_ok = ewma_ok and tiers_ok

            if not test_ok:
                all_passed = False
                print(f"  FAIL: {sched_name}")
                print(f"    max EWMA diff: {max_ewma_diff:.8e}")
                print(f"    tier mismatches: {tier_mismatches} / {sc.epochs * sc.N}")
                for e in range(sc.epochs):
                    for n in range(sc.N):
                        if abs(real_ewma[e, n] - env_ewma[e, n]) >= 1e-9 or real_tiers[e, n] != env_tiers[e, n]:
                            print(f"    First mismatch: epoch={e+1}, node={node_ids[n]}")
                            print(f"      Real: EWMA={real_ewma[e, n]:.8f}, Tier={real_tiers[e, n]}")
                            print(f"      Env:  EWMA={env_ewma[e, n]:.8f}, Tier={env_tiers[e, n]}")
                            break
                    else:
                        continue
                    break
            else:
                print(f"  PASS: {sched_name:<36} | max EWMA diff={max_ewma_diff:.2e} | Tier mismatch=0")

    print("\n" + "=" * 80)
    print(f"FIDELITY SUITE STATUS: {'ALL PASSED (Exact match to 1e-9)' if all_passed else 'FAILED'}")
    print(f"OBSERVATION VECTOR:    {'CLEAN (No NaN / Inf found)' if no_nan_observed else 'CONTAINS NaN/Inf'}")
    print("=" * 80)

    # 4. Performance throughput benchmark
    print("\n[3/3] Benchmarking Replay Throughput (target > 50,000 steps/sec)...")
    benchmark_env = DecenWatchEnv(scenario_data=cached_data, discrete_mode=True)
    benchmark_env.reset()

    n_steps = 100_000
    t0 = time.perf_counter()
    action = 0  # Discrete default profile
    for _ in range(n_steps):
        obs, reward, terminated, truncated, info = benchmark_env.step(action)
        if terminated:
            benchmark_env.reset()
    t_elapsed = time.perf_counter() - t0

    steps_per_sec = n_steps / t_elapsed
    print(f"  Processed {n_steps:,} steps in {t_elapsed:.3f} s")
    print(f"  Throughput: {steps_per_sec:,.0f} steps/second (Target > 50,000 steps/sec: {'MET' if steps_per_sec >= 50000 else 'NOT MET'})")
    print("=" * 80)

    return all_passed and no_nan_observed and (steps_per_sec >= 50000)


if __name__ == "__main__":
    success = test_fidelity()
    sys.exit(0 if success else 1)
