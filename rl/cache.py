"""
rl/cache.py

Headless ML Consensus Engine simulation cache builder and storage module.
Pre-computes and caches action-independent raw ML scores and features across
scenarios to accelerate Gymnasium environment stepping by > 10,000x.
"""

import os
import sys
import copy
import json
import time
import multiprocessing
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import networkx as nx

# Add paths
NODE_SERVICE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "node_service"))
if NODE_SERVICE_DIR not in sys.path:
    sys.path.insert(0, NODE_SERVICE_DIR)

from src.ml_consensus_engine import MLConsensusEngine
from .attacks import ScenarioSpec, generate_scenario

DEFAULT_CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "cache_data"))


def reset_engine_state(engine: MLConsensusEngine) -> None:
    """
    Resets all historical buffers, graph, and tracking structures in-place
    without reloading joblib models from disk.
    """
    engine.node_latency_history.clear()
    engine.node_failure_history.clear()
    engine.node_ssl_history.clear()
    engine.node_agreement_history.clear()
    engine.node_report_times.clear()
    engine.reputation.clear()
    engine.reputation_history.clear()
    engine.ewma_reputations.clear()
    engine.anomaly_probabilities.clear()
    engine.graph = nx.DiGraph()
    engine.graph_trust_scores.clear()
    engine.graph_anomaly_scores.clear()
    engine.consensus_votes.clear()
    engine.consensus_decisions.clear()
    engine.mitigation_actions.clear()
    engine.monitoring_history.clear()
    if hasattr(engine, "last_batch_scores"):
        engine.last_batch_scores.clear()
    # CRITICAL: strictly disable disk persistence
    engine.save_state = lambda: None


def build_cache(
    spec: ScenarioSpec,
    engine: Optional[MLConsensusEngine] = None,
    cache_dir: Optional[str] = None,
    overwrite: bool = False,
) -> str:
    """
    Runs the real EnhancedMLConsensusEngine once on the scenario report stream
    with default alpha, extracts pre-EWMA scores, and persists to a .npz file
    keyed by scenario hash.

    Returns the absolute path of the created .npz cache file.
    """
    target_dir = cache_dir or DEFAULT_CACHE_DIR
    os.makedirs(target_dir, exist_ok=True)

    scenario_hash = spec.get_scenario_hash()
    cache_path = os.path.join(target_dir, f"{scenario_hash}.npz")

    if os.path.exists(cache_path) and not overwrite:
        return cache_path

    # Instantiate or reset engine
    if engine is None:
        engine = MLConsensusEngine(node_id="cache_leader", alpha=0.30)
    reset_engine_state(engine)

    # Generate canonical reports and labels
    reports_by_epoch, labels = generate_scenario(spec)
    node_ids = sorted(list(labels.keys()))
    n_nodes = len(node_ids)
    n_epochs = spec.epochs

    # Pre-allocate output arrays in float64 for exact machine precision (< 1e-9)
    raw_scores = np.zeros((n_epochs, n_nodes), dtype=np.float64)
    rf_probs = np.zeros((n_epochs, n_nodes), dtype=np.float64)
    agreement_rates = np.zeros((n_epochs, n_nodes), dtype=np.float64)
    latency_vars = np.zeros((n_epochs, n_nodes), dtype=np.float64)

    # Intercept raw batch reputation and extracted features
    captured_raw: Dict[str, float] = {}
    orig_calc = engine.calculate_batch_reputation

    def capture_batch(features_list):
        raw = orig_calc(features_list)
        for f, r in zip(features_list, raw):
            nid = f.get("node_id") or f.get("node_address")
            if nid:
                captured_raw[nid] = float(r)
        return raw

    engine.calculate_batch_reputation = capture_batch

    captured_feats: Dict[str, Dict] = {}
    orig_extract = engine._extract_features_from_reports

    def capture_extract(reports):
        feats = orig_extract(reports)
        captured_feats.clear()
        captured_feats.update(feats)
        return feats

    engine._extract_features_from_reports = capture_extract

    # Execute all epochs sequentially through production ML pipeline
    for ep in range(1, n_epochs + 1):
        ep_reports = copy.deepcopy(reports_by_epoch[ep])
        engine.process_epoch_consensus(ep, ep_reports)

        for col_idx, nid in enumerate(node_ids):
            # 1. Raw meta-learner output (pre-EWMA)
            raw_scores[ep - 1, col_idx] = captured_raw.get(nid, 0.5)

            # 2. RF probability of honest
            sc = engine.last_batch_scores.get(nid, {})
            rf_probs[ep - 1, col_idx] = sc.get("rf_prob_honest", 0.5)

            # 3. Peer agreement rate & latency variance
            feat = captured_feats.get(nid, {})
            agreement_rates[ep - 1, col_idx] = feat.get("peer_agreement_rate", 1.0)
            latency_vars[ep - 1, col_idx] = feat.get("latency_var", 0.0)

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

    # Save to compressed .npz archive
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


def load_cache(
    spec_or_hash: Union[ScenarioSpec, str],
    cache_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Loads cached scenario telemetry from .npz file.
    """
    target_dir = cache_dir or DEFAULT_CACHE_DIR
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


# Worker process global engine for multiprocessing pool
_worker_engine: Optional[MLConsensusEngine] = None


def _init_worker() -> None:
    global _worker_engine
    _worker_engine = MLConsensusEngine(node_id="cache_worker", alpha=0.30)
    _worker_engine.save_state = lambda: None


def _worker_task(args: Tuple[ScenarioSpec, Optional[str], bool]) -> str:
    global _worker_engine
    spec, cache_dir, overwrite = args
    if _worker_engine is None:
        _init_worker()
    return build_cache(spec, engine=_worker_engine, cache_dir=cache_dir, overwrite=overwrite)


def build_cache_parallel(
    specs: List[ScenarioSpec],
    n_workers: int = 4,
    cache_dir: Optional[str] = None,
    overwrite: bool = False,
) -> List[str]:
    """
    Builds scenario caches in parallel using a worker pool.
    Each worker initializes and pre-loads the ML models once.
    """
    if n_workers <= 1 or len(specs) <= 1:
        # Sequential path
        engine = MLConsensusEngine(node_id="cache_leader", alpha=0.30)
        engine.save_state = lambda: None
        paths = []
        for s in specs:
            paths.append(build_cache(s, engine=engine, cache_dir=cache_dir, overwrite=overwrite))
        return paths

    task_args = [(s, cache_dir, overwrite) for s in specs]
    with multiprocessing.Pool(processes=n_workers, initializer=_init_worker) as pool:
        paths = pool.map(_worker_task, task_args)
    return paths

