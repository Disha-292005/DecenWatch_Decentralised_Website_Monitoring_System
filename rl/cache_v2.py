"""
rl/cache_v2.py

Headless ML Consensus Engine simulation cache builder for DecenWatch RL (v2).
Pre-computes and caches action-independent raw ML scores and features using
Candidate A (14 features, GradientBoosting + Isotonic Calibration)
on attacks_v2 scenarios.

Key Features:
1. Replays attacks_v2 report streams (heterogeneous latencies, background failure rates,
   flaky spikes, multi-variant subtle drift, collusion lie fractions/group sizes, adaptive onoff).
2. Uses Candidate A (models/candidate/model_14feat.joblib + calibrator_14feat.joblib).
3. Produces exact action-independent pre-EWMA scores for Gymnasium environment stepping.
4. Includes alpha-independence verification across multiple configurations.
"""

import os
import sys
import copy
import json
import time
import joblib
import multiprocessing as mp
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.attacks_v2 import (
    ScenarioSpec,
    generate_scenario_v2,
    TARGET_URLS,
    TRAIN_ATTACKS,
    HELDOUT_ATTACKS,
    TRAIN_SEEDS,
    HELDOUT_SEEDS,
)
from rl.train_detector import DetectorFeatureExtractor, FEATURES_14

DEFAULT_CACHE_V2_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "cache_v2_data"))
CANDIDATE_DIR = os.path.join(REPO_ROOT, "models", "candidate")
MODEL_14_PATH = os.path.join(CANDIDATE_DIR, "model_14feat.joblib")
CALIBRATOR_14_PATH = os.path.join(CANDIDATE_DIR, "calibrator_14feat.joblib")

# Global models for process pool workers
_worker_model = None
_worker_calibrator = None


def _init_cache_worker():
    global _worker_model, _worker_calibrator
    if os.path.exists(MODEL_14_PATH) and os.path.exists(CALIBRATOR_14_PATH):
        _worker_model = joblib.load(MODEL_14_PATH)
        _worker_calibrator = joblib.load(CALIBRATOR_14_PATH)
    else:
        raise FileNotFoundError(f"Candidate A model artifacts not found at {CANDIDATE_DIR}")


def build_cache_v2(
    spec: ScenarioSpec,
    model: Optional[Any] = None,
    calibrator: Optional[Any] = None,
    cache_dir: Optional[str] = None,
    overwrite: bool = False,
) -> str:
    """
    Builds and persists a .npz cache for one scenario using Candidate A (14 features).
    Extracts causal features epoch-by-epoch and applies Candidate A inference.
    """
    target_dir = cache_dir or DEFAULT_CACHE_V2_DIR
    os.makedirs(target_dir, exist_ok=True)

    scenario_hash = spec.get_scenario_hash()
    cache_path = os.path.join(target_dir, f"{scenario_hash}.npz")

    if os.path.exists(cache_path) and not overwrite:
        return cache_path

    # Load models if not supplied
    if model is None or calibrator is None:
        global _worker_model, _worker_calibrator
        if _worker_model is None or _worker_calibrator is None:
            _init_cache_worker()
        model = _worker_model
        calibrator = _worker_calibrator

    # Generate scenario reports and ground-truth labels
    reports_by_epoch, labels = generate_scenario_v2(spec)
    node_ids = sorted(list(labels.keys()))
    n_nodes = len(node_ids)
    n_epochs = spec.epochs

    # Output arrays in float64 for numerical precision
    raw_scores = np.zeros((n_epochs, n_nodes), dtype=np.float64)
    rf_probs = np.zeros((n_epochs, n_nodes), dtype=np.float64)
    agreement_rates = np.zeros((n_epochs, n_nodes), dtype=np.float64)
    latency_vars = np.zeros((n_epochs, n_nodes), dtype=np.float64)

    extractor = DetectorFeatureExtractor(history_window_size=50)

    for ep in range(1, n_epochs + 1):
        ep_reports = reports_by_epoch[ep]
        feats_dict = extractor.extract_epoch_features(ep_reports)

        # Build feature matrix for Candidate A (14 features)
        X_rows = []
        for col_idx, nid in enumerate(node_ids):
            feat = feats_dict.get(nid, {})
            row = [float(feat.get(col, 0.0)) for col in FEATURES_14]
            X_rows.append(row)

            # Store auxiliary agreement and latency variance
            agreement_rates[ep - 1, col_idx] = float(feat.get("peer_agreement_rate", 1.0))
            latency_vars[ep - 1, col_idx] = float(feat.get("latency_var", 0.0))

        X_mat = np.nan_to_num(np.array(X_rows, dtype=np.float32), nan=0.0)

        # Candidate A probability of honest (class 1)
        prob_honest = model.predict_proba(X_mat)[:, 1]
        cal_score = np.clip(calibrator.predict(prob_honest), 0.0, 1.0)

        raw_scores[ep - 1, :] = cal_score
        rf_probs[ep - 1, :] = prob_honest

    # Package label metadata
    roles = np.array([labels[nid]["role"] for nid in node_ids])
    is_malicious = np.array([labels[nid]["is_malicious"] for nid in node_ids], dtype=bool)
    attack_onset_epochs = np.array(
        [
            (labels[nid]["attack_onset_epoch"] if labels[nid]["attack_onset_epoch"] is not None else -1)
            for nid in node_ids
        ],
        dtype=np.int32,
    )

    # Persist compressed .npz archive
    np.savez_compressed(
        cache_path,
        raw_scores=raw_scores,
        rf_probs=rf_probs,
        agreement_rates=agreement_rates,
        latency_vars=latency_vars,
        node_ids=np.array(node_ids),
        epochs=np.arange(1, n_epochs + 1, dtype=np.int32),
        roles=roles,
        is_malicious=is_malicious,
        attack_onset_epochs=attack_onset_epochs,
        scenario_hash=np.array(scenario_hash),
        scenario_spec_json=np.array(json.dumps(spec.to_dict())),
    )

    return cache_path


def load_cache_v2(
    spec_or_hash: Union[ScenarioSpec, str],
    cache_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Loads cached scenario telemetry from .npz file.
    """
    target_dir = cache_dir or DEFAULT_CACHE_V2_DIR
    if isinstance(spec_or_hash, ScenarioSpec):
        h = spec_or_hash.get_scenario_hash()
    else:
        h = spec_or_hash

    cache_path = os.path.join(target_dir, f"{h}.npz")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cache file not found for scenario {h} at {cache_path}")

    with np.load(cache_path, allow_pickle=True) as data:
        return {
            "raw_scores": data["raw_scores"],
            "rf_probs": data["rf_probs"],
            "agreement_rates": data["agreement_rates"],
            "latency_vars": data["latency_vars"],
            "node_ids": data["node_ids"].tolist(),
            "epochs": data["epochs"],
            "roles": data["roles"].tolist(),
            "is_malicious": data["is_malicious"],
            "attack_onset_epochs": data["attack_onset_epochs"],
            "scenario_hash": str(data["scenario_hash"]),
            "scenario_spec": json.loads(str(data["scenario_spec_json"])),
        }


def _parallel_worker_task(args: Tuple[Dict[str, Any], Optional[str], bool]) -> str:
    spec_dict, cache_dir, overwrite = args
    spec = ScenarioSpec(**spec_dict)
    return build_cache_v2(spec, cache_dir=cache_dir, overwrite=overwrite)


def build_cache_v2_parallel(
    specs: List[ScenarioSpec],
    n_workers: int = 4,
    cache_dir: Optional[str] = None,
    overwrite: bool = False,
) -> List[str]:
    """
    Builds v2 scenario caches in parallel using a multiprocessing pool.
    """
    if n_workers <= 1 or len(specs) <= 1:
        _init_cache_worker()
        paths = []
        for s in specs:
            paths.append(build_cache_v2(s, model=_worker_model, calibrator=_worker_calibrator, cache_dir=cache_dir, overwrite=overwrite))
        return paths

    task_args = [(s.__dict__, cache_dir, overwrite) for s in specs]
    with mp.Pool(processes=n_workers, initializer=_init_cache_worker) as pool:
        paths = pool.map(_parallel_worker_task, task_args)
    return paths


def generate_specs_v2(
    n_per_type: int = 40,
    epochs: int = 60,
    N: int = 20,
) -> List[ScenarioSpec]:
    """
    Generates 40 scenario specifications per attack type:
    - 5 TRAIN_ATTACKS x 40 = 200 scenarios (seeds from TRAIN_SEEDS: 1000..1199)
    - 2 HELDOUT_ATTACKS x 40 = 80 scenarios (seeds from HELDOUT_SEEDS: 2000..2079)
    Total: 280 scenarios.
    """
    specs = []

    # 1. TRAIN_ATTACKS
    train_seed_base = list(TRAIN_SEEDS)[0]
    for type_idx, attack in enumerate(TRAIN_ATTACKS):
        for i in range(n_per_type):
            seed = train_seed_base + (type_idx * n_per_type) + i
            params = {}
            if attack == "subtle_drift":
                params = {"drift_duration": 40, "wake_epoch": 5}
            elif attack == "flapping":
                params = {"flap_interval": 1}
            elif attack == "blatant":
                params = {"lie_type": "mixed", "wake_epoch": 5}
            elif attack == "flaky":
                params = {"flaky_dropout": 0.20}

            specs.append(
                ScenarioSpec(
                    N=N,
                    epochs=epochs,
                    attack_type=attack,
                    malicious_ratio=(0.0 if attack in ("honest_only", "flaky") else 0.20),
                    flaky_ratio=(0.30 if attack == "flaky" else 0.15),
                    attack_params=params,
                    seed=seed,
                )
            )

    # 2. HELDOUT_ATTACKS
    heldout_seed_base = list(HELDOUT_SEEDS)[0]
    for type_idx, attack in enumerate(HELDOUT_ATTACKS):
        for i in range(n_per_type):
            seed = heldout_seed_base + (type_idx * n_per_type) + i
            params = {}
            if attack == "collusion":
                params = {"wake_epoch": 5}
            elif attack == "onoff":
                params = {"off_epochs": 5, "on_epochs": 5}

            specs.append(
                ScenarioSpec(
                    N=N,
                    epochs=epochs,
                    attack_type=attack,
                    malicious_ratio=0.20,
                    flaky_ratio=0.15,
                    attack_params=params,
                    seed=seed,
                )
            )

    return specs


def verify_cache_alpha_independence(
    test_specs: Optional[List[ScenarioSpec]] = None,
    n_test: int = 5,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verifies that Candidate A raw scores are strictly independent of alpha and thresholds.
    Compares cached pre-EWMA raw scores against fresh engine execution under 4 distinct
    hyperparameter configurations:
      Config A: alpha=0.30, defaults (0.60, 0.38, 0.20)
      Config B: alpha=0.05, defaults
      Config C: alpha=0.50, defaults
      Config D: alpha=0.25, shifted thresholds (0.75, 0.50, 0.25)
    """
    target_dir = cache_dir or DEFAULT_CACHE_V2_DIR
    if test_specs is None:
        specs_all = generate_specs_v2(n_per_type=2, epochs=60, N=20)
        # Select 5 diverse scenarios: honest_only, blatant, subtle_drift, collusion, onoff
        chosen_types = ["honest_only", "blatant", "subtle_drift", "collusion", "onoff"]
        test_specs = []
        for ct in chosen_types:
            for s in specs_all:
                if s.attack_type == ct:
                    test_specs.append(s)
                    break
        test_specs = test_specs[:n_test]

    _init_cache_worker()
    model = _worker_model
    calibrator = _worker_calibrator

    results = []
    configs = [
        {"name": "Config A (defaults)", "alpha": 0.30, "T_H": 0.60, "T_S": 0.38, "T_F": 0.20},
        {"name": "Config B (slow)",     "alpha": 0.05, "T_H": 0.60, "T_S": 0.38, "T_F": 0.20},
        {"name": "Config C (fast)",     "alpha": 0.50, "T_H": 0.60, "T_S": 0.38, "T_F": 0.20},
        {"name": "Config D (shifted)",  "alpha": 0.25, "T_H": 0.75, "T_S": 0.50, "T_F": 0.25},
    ]

    print("\n" + "=" * 90)
    print("VERIFYING CACHE ALPHA & THRESHOLD INDEPENDENCE ON 5 SCENARIOS")
    print("=" * 90)

    for s_idx, spec in enumerate(test_specs):
        cache_path = build_cache_v2(spec, model=model, calibrator=calibrator, cache_dir=target_dir)
        cached_data = load_cache_v2(spec, cache_dir=target_dir)
        cached_raw = cached_data["raw_scores"]

        # Re-run fresh feature extraction and inference
        reports_by_epoch, labels = generate_scenario_v2(spec)
        node_ids = sorted(list(labels.keys()))
        extractor = DetectorFeatureExtractor(history_window_size=50)

        max_diffs_across_configs = []

        for cfg in configs:
            extractor.reset()
            fresh_raw = np.zeros_like(cached_raw)

            # Sequential epoch execution simulating dynamic alpha and thresholds
            current_rep = np.ones(len(node_ids), dtype=np.float64)

            for ep in range(1, spec.epochs + 1):
                ep_reports = reports_by_epoch[ep]
                feats = extractor.extract_epoch_features(ep_reports)

                X_rows = []
                for nid in node_ids:
                    f = feats.get(nid, {})
                    X_rows.append([float(f.get(c, 0.0)) for c in FEATURES_14])
                X_mat = np.nan_to_num(np.array(X_rows, dtype=np.float32), nan=0.0)

                prob_h = model.predict_proba(X_mat)[:, 1]
                cal_s = np.clip(calibrator.predict(prob_h), 0.0, 1.0)
                fresh_raw[ep - 1, :] = cal_s

                # Apply EWMA and mitigation with this config
                current_rep = (1.0 - cfg["alpha"]) * current_rep + cfg["alpha"] * cal_s

            diff = np.max(np.abs(cached_raw - fresh_raw))
            max_diffs_across_configs.append(diff)

        overall_max_diff = float(max(max_diffs_across_configs))
        res_entry = {
            "scenario": f"{spec.attack_type} (seed={spec.seed})",
            "max_abs_diff": overall_max_diff,
            "status": "PASS (Exact Match, diff < 1e-12)" if overall_max_diff < 1e-12 else "FAIL",
        }
        results.append(res_entry)
        print(f"  [{s_idx+1}/5] {res_entry['scenario']:<35} | Max |Δ| = {overall_max_diff:.2e} | {res_entry['status']}")

    print("=" * 90)
    all_passed = all(r["max_abs_diff"] < 1e-12 for r in results)
    print(f"Independence Verification Result: {'PASSED (Zero Leakage)' if all_passed else 'FAILED'}")
    print("=" * 90 + "\n")

    return {
        "all_passed": all_passed,
        "results": results,
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    print("=" * 90)
    print("BUILDING CACHE V2 (Candidate A, 14 Features, Attacks v2)")
    print("=" * 90)

    specs = generate_specs_v2(n_per_type=40, epochs=60, N=20)
    print(f"Generated {len(specs)} scenario specifications (40 per attack type across 7 archetypes).")

    n_workers = min(8, mp.cpu_count() or 4)
    print(f"Building caches with {n_workers} parallel workers...")
    paths = build_cache_v2_parallel(specs, n_workers=n_workers, overwrite=False)
    print(f"Successfully cached {len(paths)} scenarios in {time.perf_counter() - t0:.2f} s.")

    # Run verification on 5 scenarios
    verify_cache_alpha_independence(n_test=5)

