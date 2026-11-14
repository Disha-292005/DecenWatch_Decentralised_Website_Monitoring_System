"""
rl/test_cache.py

Verification suite for the DecenWatch simulation cache.
Validates:
1. Cache fidelity: cached pre-EWMA raw scores strictly match fresh engine
   runs across both alpha=0.05 and alpha=0.50 (max absolute difference < 1e-9)
   for 5 representative scenarios.
2. Builder performance: measures and reports throughput in scenarios/min
   and node-epochs/min.
"""

import os
import sys
import copy
import time
import numpy as np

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


def run_fresh_engine_raw(
    spec: ScenarioSpec,
    alpha: float,
    reports_by_epoch: dict,
    engine: MLConsensusEngine,
) -> np.ndarray:
    """
    Executes a fresh engine run on the exact scenario report stream with a specific alpha.
    Returns array of shape (epochs, N) of raw pre-EWMA meta-learner scores.
    """
    engine.alpha = float(alpha)
    reset_engine_state(engine)

    node_ids = sorted(list(reports_by_epoch[1][0].keys()))  # will extract below
    # Extract unique node IDs from epoch 1
    unique_nids = sorted(list(set(
        r.get("node_id") or r.get("node_address") for r in reports_by_epoch[1]
    )))
    n_nodes = len(unique_nids)
    n_epochs = spec.epochs

    raw_scores = np.zeros((n_epochs, n_nodes), dtype=np.float32)

    captured_raw = {}
    orig_calc = engine.calculate_batch_reputation

    def capture_batch(features_list):
        raw = orig_calc(features_list)
        for f, r in zip(features_list, raw):
            nid = f.get("node_id") or f.get("node_address")
            if nid:
                captured_raw[nid] = float(r)
        return raw

    engine.calculate_batch_reputation = capture_batch

    for ep in range(1, n_epochs + 1):
        ep_reports = copy.deepcopy(reports_by_epoch[ep])
        engine.process_epoch_consensus(ep, ep_reports)
        for col_idx, nid in enumerate(unique_nids):
            raw_scores[ep - 1, col_idx] = captured_raw.get(nid, 0.5)

    return raw_scores


def main():
    print("=" * 75)
    print("DECENWATCH RL CACHE VERIFICATION AND BENCHMARK SUITE")
    print("=" * 75)

    # 1. Define 5 representative scenarios (covering train and held-out attack types)
    test_scenarios = [
        ScenarioSpec(
            N=20, epochs=15, attack_type="blatant", malicious_ratio=0.20, flaky_ratio=0.15,
            attack_params={"lie_type": "mixed", "wake_epoch": 1}, seed=1001
        ),
        ScenarioSpec(
            N=20, epochs=15, attack_type="subtle_drift", malicious_ratio=0.20, flaky_ratio=0.20,
            attack_params={"drift_duration": 15, "wake_epoch": 2}, seed=1002
        ),
        ScenarioSpec(
            N=20, epochs=15, attack_type="flapping", malicious_ratio=0.20, flaky_ratio=0.15,
            attack_params={"flap_interval": 1}, seed=1003
        ),
        ScenarioSpec(
            N=20, epochs=15, attack_type="collusion", malicious_ratio=0.25, flaky_ratio=0.15,
            attack_params={"wake_epoch": 1}, seed=2001
        ),
        ScenarioSpec(
            N=20, epochs=15, attack_type="onoff", malicious_ratio=0.20, flaky_ratio=0.20,
            attack_params={"off_epochs": 4, "on_epochs": 4}, seed=2002
        ),
    ]

    # Pre-load worker engine for test runner
    test_engine = MLConsensusEngine(node_id="test_runner", alpha=0.30)
    test_engine.save_state = lambda: None

    print(f"\n[PHASE 1] Building cache for {len(test_scenarios)} test scenarios...")
    t_start = time.perf_counter()

    cached_paths = []
    for i, spec in enumerate(test_scenarios, 1):
        print(f"  Building Scenario {i}/5: attack={spec.attack_type:<12} (seed={spec.seed})...", end="", flush=True)
        t_sc = time.perf_counter()
        p = build_cache(spec, engine=test_engine, overwrite=True)
        cached_paths.append(p)
        print(f" done in {(time.perf_counter() - t_sc):.2f}s")

    t_build_total = time.perf_counter() - t_start
    total_node_epochs = sum(s.N * s.epochs for s in test_scenarios)

    scenarios_per_min = (len(test_scenarios) / t_build_total) * 60.0
    node_epochs_per_min = (total_node_epochs / t_build_total) * 60.0

    print(f"\n--- Cache Builder Performance Summary ---")
    print(f"  Total build time:      {t_build_total:.2f} s for {len(test_scenarios)} scenarios ({total_node_epochs} node-epochs)")
    print(f"  Throughput (single):   {scenarios_per_min:.2f} scenarios/minute")
    print(f"  Throughput (single):   {node_epochs_per_min:.2f} node-epochs/minute")

    # 2. Verify cache equality against fresh engine runs at alpha=0.05 and alpha=0.50
    print(f"\n[PHASE 2] Validating Cache Fidelity Against Fresh Engine Runs...")
    print(f"  Tolerance threshold: max absolute difference < 1e-9\n")

    all_passed = True
    results = []

    for i, spec in enumerate(test_scenarios, 1):
        cached_data = load_cache(spec)
        cached_raw = cached_data["raw_scores"]

        # Generate the exact same report stream
        reports_by_epoch, _ = generate_scenario(spec)

        # Fresh run with alpha=0.05
        fresh_raw_005 = run_fresh_engine_raw(spec, alpha=0.05, reports_by_epoch=reports_by_epoch, engine=test_engine)
        max_diff_005 = float(np.max(np.abs(cached_raw - fresh_raw_005)))

        # Fresh run with alpha=0.50
        fresh_raw_050 = run_fresh_engine_raw(spec, alpha=0.50, reports_by_epoch=reports_by_epoch, engine=test_engine)
        max_diff_050 = float(np.max(np.abs(cached_raw - fresh_raw_050)))

        pass_005 = max_diff_005 < 1e-9
        pass_050 = max_diff_050 < 1e-9
        scenario_passed = pass_005 and pass_050
        if not scenario_passed:
            all_passed = False

        status_str = "PASSED" if scenario_passed else "FAILED"
        print(f"  Scenario {i} [{spec.attack_type:<12}]: {status_str}")
        print(f"    vs alpha=0.05 fresh run: max diff = {max_diff_005:.8e} ({'OK' if pass_005 else 'FAIL'})")
        print(f"    vs alpha=0.50 fresh run: max diff = {max_diff_050:.8e} ({'OK' if pass_050 else 'FAIL'})")

        results.append({
            "scenario": i,
            "attack_type": spec.attack_type,
            "seed": spec.seed,
            "max_diff_005": max_diff_005,
            "max_diff_050": max_diff_050,
            "status": status_str,
        })

    print("\n" + "=" * 75)
    print(f"OVERALL STATUS: {'ALL TESTS PASSED (max abs diff < 1e-9)' if all_passed else 'TESTS FAILED'}")
    print("=" * 75)

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

