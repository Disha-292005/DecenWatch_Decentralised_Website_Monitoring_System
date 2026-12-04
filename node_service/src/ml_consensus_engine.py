#!/usr/bin/env python3
"""
Enhanced ML Consensus Engine integrating ML_MINOR capabilities
Combines RF + IF fusion with EWMA smoothing and 4-tier mitigation
"""

import os
import json
import math
import socket
from dataclasses import dataclass, asdict
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import scipy.stats
import networkx as nx
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import logging
import hashlib
import time
from datetime import datetime, timedelta
import asyncio

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Set debug level
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

class MitigationDecision:
    def __init__(self, status: str, action: str, shard: str):
        self.status = status  # HEALTHY/SUSPICIOUS/FAULTY/MALICIOUS
        self.action = action  # ALLOW/WARN/QUARANTINE/SLASHED
        self.shard = shard    # PRIMARY/MONITORING/QUARANTINE/SLASHED

class EnhancedMLConsensusEngine:
    """
    Enhanced ML consensus engine with ML_MINOR integration
    """
    
    # Shard constants
    PRIMARY = "PRIMARY"
    MONITORING = "MONITORING"
    QUARANTINE = "QUARANTINE"
    SLASHED = "SLASHED"
    
    @staticmethod
    def _read_ewma_alpha(constructor_alpha: float) -> float:
        """
        Resolve the EWMA smoothing factor.

        Priority (highest first):
          1. Value passed explicitly to __init__ (only used by tests / benchmarks
             that hard-code a specific alpha).
          2. MONITORING_EWMA_ALPHA environment variable.
          3. Hard-coded default of 0.3.

        The default (0.3) is not an empirically derived optimum — it is a
        reasonable starting point.  Set MONITORING_EWMA_ALPHA in .env and
        restart the node to change reputation smoothing without touching code.

        Range: (0, 1).  Values closer to 1 react faster to new data;
        values closer to 0 smooth more heavily.
        """
        # If a non-default value was passed in code, honour it (e.g. tests).
        if constructor_alpha != 0.3:
            return constructor_alpha

        raw = os.getenv("MONITORING_EWMA_ALPHA", "").strip()
        if not raw:
            return 0.3  # env not set — use default

        try:
            val = float(raw)
        except ValueError:
            logger.warning(
                f"MONITORING_EWMA_ALPHA='{raw}' is not a valid float — "
                "falling back to default 0.3."
            )
            return 0.3

        if not (0.0 < val < 1.0):
            logger.warning(
                f"MONITORING_EWMA_ALPHA={val} is outside (0, 1) — "
                "falling back to default 0.3."
            )
            return 0.3

        return val

    def __init__(self, node_id: str, alpha: float = 0.3, iso_contamination: float = 0.15):
        self.node_id = node_id
        # EWMA smoothing factor — resolved from env or constructor argument.
        # Default 0.3 is not empirically optimised; see _read_ewma_alpha().
        self.alpha = self._read_ewma_alpha(alpha)
        self.iso_contamination = iso_contamination
        
        # History buffers
        self.node_latency_history = defaultdict(list)
        self.node_failure_history = defaultdict(list)
        self.node_ssl_history = defaultdict(list)
        self.node_agreement_history = defaultdict(list)
        self.node_report_times = defaultdict(list)
        self.history_window_size = 50
        
        # ML Models (ML_MINOR approach)
        self.rf_model = None
        self.iso_model = None
        self.meta_model = None  # Gradient Boosting meta-learner
        self.rf_scaler = None
        self.iso_scaler = None
        self.iso_use_rf_scaler = False  # set by load_enhanced_models when use_rf_scaler flag found
        self.models_loaded = False
        
        # Candidate v3 ML Model (SHADOW mode)
        self.candidate_model = None
        self.candidate_calibrator = None
        self.candidate_features = []
        self.candidate_loaded = False
        self.candidate_model_hash = ""
        self.shadow_candidate_scores = {}
        self.shadow_ewma_reputations = {}
        self.shadow_history = defaultdict(list)  # node_id -> list of last 60 epoch shadow records
        self.candidate_v3_extractor = None
        self.act_on_candidate = os.getenv("DECENWATCH_ACT_ON_CANDIDATE", "false").lower() in ("true", "1")
        
        # Feature columns
        self.rf_feature_cols = []
        self.behavioral_cols = []
        
        # Load ML_MINOR models
        self.load_enhanced_models()
        
        # Enhanced reputation tracking with EWMA
        self.reputation = {}  # node_id -> current_reputation
        self.reputation_history = defaultdict(list)  # node_id -> [reputation_history]
        self.ewma_reputations = {}  # node_id -> ewma_reputation
        self.anomaly_probabilities = {}  # node_id -> anomaly_probability
        
        # Graph for network analysis
        self.graph = nx.DiGraph()
        self.graph_trust_scores = {}
        # Per-epoch peer-deviation anomaly scores (node_id -> [0,1], higher = more anomalous).
        # Populated by compute_graph_anomaly_scores() on every epoch before batch inference.
        self.graph_anomaly_scores: Dict[str, float] = {}
        
        # Graph trust weights
        self.w1 = 0.30  # ReputationScore weight
        self.w2 = 0.20  # GraphTrustScore weight
        self.w3 = 0.35  # RandomForestTrust weight
        self.w4 = 0.15  # IsolationForestTrust weight
        
        # Enhanced mitigation thresholds (4-tier)
        # Calibrated to real operating range: RF model P(honest) peaks at ~0.75
        # on typical demo latencies (1-8s); observed honest-node EWMA steady-state
        # is 0.61-0.64, so HEALTHY_T=0.60 keeps honest nodes firmly in PRIMARY.
        self.HEALTHY_T = 0.60      # PRIMARY  : trust >= 0.60
        self.SUSPICIOUS_T = 0.38   # MONITORING: 0.38 <= trust < 0.60
        self.FAULTY_T = 0.20       # QUARANTINE: 0.20 <= trust < 0.38

        # Optional operating point override (off by default; preserves exact shipped behavior)
        if os.getenv("DECENWATCH_USE_OPERATING_POINT", "false").lower() in ("true", "1"):
            op_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "configs", "operating_point.json")
            )
            if os.path.isfile(op_path):
                with open(op_path, "r", encoding="utf-8") as _f:
                    _sel = json.load(_f).get("selected_configuration", {})
                if _sel:
                    self.alpha = float(_sel.get("alpha", self.alpha))
                    self.HEALTHY_T = float(_sel.get("T_H", self.HEALTHY_T))
                    self.SUSPICIOUS_T = float(_sel.get("T_S", self.SUSPICIOUS_T))
                    self.FAULTY_T = float(_sel.get("T_F", self.FAULTY_T))
                    logger.info(
                        "Loaded operating_point.json (alpha=%.2f, T_H=%.2f, T_S=%.2f, T_F=%.2f)",
                        self.alpha, self.HEALTHY_T, self.SUSPICIOUS_T, self.FAULTY_T,
                    )
        
        # Consensus tracking
        self.consensus_votes = defaultdict(list)  # epoch_id -> [votes]
        self.consensus_decisions = {}  # epoch_id -> consensus_decision
        
        # Mitigation tracking
        self.mitigation_actions = {}  # node_id -> MitigationDecision
        
        # REAL SHARDING: 4 parallel shards with local processing
        self.shards = {
            'PRIMARY': [],      # High reputation nodes
            'MONITORING': [],  # Medium reputation nodes  
            'QUARANTINE': [],  # Low reputation nodes
            'SLASHED': []      # Malicious nodes
        }
        
        # Persistence
        self.state_file = os.path.join(os.path.dirname(__file__), '..', f'reputation_state_{self.node_id}.json')
        self.load_state()
        
        # In-memory monitoring history for each website
        self.monitoring_history = {}
        self.load_monitoring_history()
        
        self.shard_engines = {}  # shard_id -> local ML engine
        self.shard_results = {}  # shard_id -> local results
        
        logger.info(f"EnhancedMLConsensusEngine initialized for node {node_id}")

    def get_all_nodes_status(self) -> Dict[str, Dict]:
        """Get the current status and reputation for all known nodes"""
        status_map = {}
        # Get all unique nodes from our tracking dicts
        all_nodes = set(self.reputation.keys()) | set(self.ewma_reputations.keys()) | set(self.mitigation_actions.keys())
        
        for nid in all_nodes:
            rep = self.reputation.get(nid, 0.95)
            ewma = self.ewma_reputations.get(nid, 0.95)
            decision = self.mitigation_actions.get(nid)
            
            if decision:
                status_map[nid] = {
                    "reputation": rep,
                    "ewma_reputation": ewma,
                    "status": decision.status,
                    "action": decision.action,
                    "shard": decision.shard
                }
            else:
                # Default for nodes with no mitigation decision yet
                mitigation = self.apply_mitigation_policy(ewma)
                status_map[nid] = {
                    "reputation": rep,
                    "ewma_reputation": ewma,
                    "status": mitigation.status,
                    "action": mitigation.action,
                    "shard": mitigation.shard
                }
        return status_map

    def _assign_nodes_to_shards(self):
        """Assign nodes to shards based on current reputations"""
        self.shards = {
            'PRIMARY': [],
            'MONITORING': [],
            'QUARANTINE': [],
            'SLASHED': []
        }
        # Use reputations if ewma_reputations is empty
        source = self.ewma_reputations if self.ewma_reputations else self.reputation
        for node_id, rep in source.items():
            decision = self.apply_mitigation_policy(rep)
            self.shards[decision.shard].append(node_id)
        logger.info(f"Assigned nodes to shards: {[(k, len(v)) for k, v in self.shards.items()]}")

    def sync_state(self, reputations: Dict[str, float], mitigation_actions: Dict[str, Dict]):
        """Sync local state with external source of truth (e.g. leader decision)"""
        for node_id, rep in reputations.items():
            self.reputation[node_id] = rep
            self.ewma_reputations[node_id] = rep
            
        for node_id, action_dict in mitigation_actions.items():
            if isinstance(action_dict, dict):
                self.mitigation_actions[node_id] = MitigationDecision(
                    status=action_dict.get("status", "HEALTHY"),
                    action=action_dict.get("action", "ALLOW"),
                    shard=action_dict.get("shard", "PRIMARY")
                )
        
        # Re-assign shards based on new reputations
        self._assign_nodes_to_shards()
        self.save_state()

    def process_sharded_consensus(self, epoch_id: int, reports: List[Dict]) -> Dict:
        """
        Process consensus using sharded approach (delegates to process_epoch_consensus)
        """
        return self.process_epoch_consensus(epoch_id, reports)

    def _update_reputations_from_consensus(self, global_verdict: Dict, reports: List[Dict]) -> Dict:
        """
        Update node reputations based on agreement with global consensus
        """
        reputation_updates = {}
        
        for report in reports:
            node_id = report.get('node_id') or report.get('node_address', 'unknown')
            status = report.get('status', 'error')
            node_verdict = 'UP' if status == 'success' or report.get('is_reachable') else 'DOWN'
            
            # Check if node agreed with global consensus
            agreed = (node_verdict == global_verdict['verdict'])
            
            # Update reputation
            current_rep = self.reputation.get(node_id, 0.95)
            if agreed:
                # Small reward for agreement
                new_rep = min(1.0, current_rep + 0.01)
            else:
                # Penalty for disagreement
                new_rep = max(0.0, current_rep - 0.15)
                
            self.reputation[node_id] = new_rep
            reputation_updates[node_id] = new_rep
            
            # ALSO update EWMA
            self.apply_ewma_smoothing(node_id, new_rep)
        
        return reputation_updates

    def get_shard_assignment(self, num_shards: int = 4) -> Dict[str, int]:
        """
        Get shard assignment based on reputation sorting
        
        Args:
            num_shards: Number of shards to create
            
        Returns:
            Dict mapping node_id -> shard_id
        """
        if not self.reputation:
            return {}
        
        # Sort nodes by reputation (high to low) 
        sorted_nodes = sorted(self.reputation.items(), key=lambda x: x[1], reverse=True)
        
        # Round-robin assignment to distribute high/low rep nodes evenly
        assignment = {}
        for i, (node_id, reputation) in enumerate(sorted_nodes):
            shard_id = i % num_shards
            assignment[node_id] = shard_id
        
        return assignment

    def get_shard_distribution(self) -> Dict[str, int]:
        """Get the number of nodes in each shard"""
        dist = {"PRIMARY": 0, "MONITORING": 0, "QUARANTINE": 0, "SLASHED": 0}
        for nid, ewma in self.ewma_reputations.items():
            decision = self.apply_mitigation_policy(ewma)
            dist[decision.shard] += 1
        return dist

    def _assign_nodes_to_shards(self):
        """Assign nodes to shards based on current reputations"""
        self.shards = {
            'PRIMARY': [],
            'MONITORING': [],
            'QUARANTINE': [],
            'SLASHED': []
        }
        for node_id, rep in self.ewma_reputations.items():
            decision = self.apply_mitigation_policy(rep)
            self.shards[decision.shard].append(node_id)
        logger.info(f"Assigned nodes to shards: {[(k, len(v)) for k, v in self.shards.items()]}")
    
    def save_state(self):
        """Save current reputation state to disk"""
        try:
            state = {
                'reputation': self.reputation,
                'ewma_reputations': self.ewma_reputations,
                'last_updated': datetime.now().isoformat()
            }
            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=4)
            logger.info(f"💾 Saved reputation state for {len(self.reputation)} nodes")
        except Exception as e:
            logger.error(f"Failed to save reputation state: {e}")

    def load_state(self):
        """Load reputation state from disk"""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f:
                    state = json.load(f)
                self.reputation = state.get('reputation', {})
                self.ewma_reputations = state.get('ewma_reputations', {})
                
                # Apply mitigation policy to loaded reputations to initialize tiers
                for nid, rep in self.reputation.items():
                    self.mitigation_actions[nid] = self.apply_mitigation_policy(rep)
                
                logger.info(f"📂 Loaded reputation state for {len(self.reputation)} nodes and initialized tiers")
            except Exception as e:
                logger.error(f"Failed to load reputation state: {e}")
        else:
            logger.info("No existing reputation state found, starting fresh")

    def load_enhanced_models(self):
        """Load ML_MINOR models with proper scaler handling"""
        try:
            # Try multiple possible paths for models
            possible_paths = [
                os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models')),
                os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'ML_MINOR', 'models'),
                os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), 'ML_MINOR', 'models'),
                os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'ML_MINOR', 'models')),
                os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'ML_MINOR', 'models')),
            ]
            
            model_path = None
            for path in possible_paths:
                if os.path.exists(path) and os.path.isfile(os.path.join(path, 'rf_backbone.joblib')):
                    model_path = path
                    logger.info(f"Found models at: {model_path}")
                    break
            
            if not model_path:
                raise FileNotFoundError(f"Could not find models in any of these paths: {possible_paths}")
            
            # Load Random Forest model
            rf_artifact = joblib.load(os.path.join(model_path, 'rf_backbone.joblib'))
            self.rf_model = rf_artifact['model']
            self.rf_feature_cols = list(rf_artifact['feature_cols'])
            
            # CRITICAL FIX: Load the saved scaler from artifact
            if 'scaler' in rf_artifact and rf_artifact['scaler'] is not None:
                self.rf_scaler = rf_artifact['scaler']
                logger.info(f"✅ Loaded trained RF scaler from artifact")
            else:
                # Fallback: create a new scaler (will need fitting)
                rf_scaler_type = rf_artifact.get('scaler_type', 'standard')
                if rf_scaler_type == 'minmax':
                    self.rf_scaler = MinMaxScaler()
                else:
                    self.rf_scaler = StandardScaler()
                logger.warning("⚠️ No trained scaler found in RF artifact, created new scaler")
            
            # Load Isolation Forest model
            iso_artifact = joblib.load(os.path.join(model_path, 'iso_backbone.joblib'))
            self.iso_model = iso_artifact['model']
            # Handle different model artifact structures
            if isinstance(iso_artifact, dict):
                self.behavioral_cols = list(iso_artifact.get('behavioral_cols', iso_artifact.get('feature_cols', [])))
                self.iso_scaler = iso_artifact.get('scaler')
                iso_min_saved = iso_artifact.get('iso_min')
                iso_max_saved = iso_artifact.get('iso_max')
            else:
                # If iso_artifact is the model itself, use RF features as fallback
                self.behavioral_cols = self.rf_feature_cols
                self.iso_scaler = None
                iso_min_saved = None
                iso_max_saved = None

            # FIX: Calibrate ISO bounds if not stored in artifact.
            # The artifact was saved without iso_min/iso_max, so we compute
            # realistic bounds by scoring a synthetic representative dataset.
            if iso_min_saved is None or iso_max_saved is None:
                try:
                    n_features = len(self.behavioral_cols)
                    # Generate synthetic samples covering the expected operating range
                    rng = np.random.default_rng(42)
                    cal_samples = rng.uniform(
                        [0] * n_features,
                        [5000, 1e7, 3000, 7000, 10000, 1.0][:n_features],
                        (1000, n_features)
                    )
                    if self.iso_scaler is not None and hasattr(self.iso_scaler, 'mean_'):
                        cal_samples = self.iso_scaler.transform(cal_samples)
                    cal_scores = -self.iso_model.decision_function(cal_samples)
                    self.iso_min = float(cal_scores.min())
                    self.iso_max = float(cal_scores.max())
                    logger.info(f"✅ Calibrated ISO bounds from synthetic data: min={self.iso_min:.4f} max={self.iso_max:.4f}")
                except Exception as cal_e:
                    logger.warning(f"⚠️ ISO calibration failed ({cal_e}), using fallback bounds")
                    self.iso_min = 0.30
                    self.iso_max = 0.35
            else:
                self.iso_min = iso_min_saved
                self.iso_max = iso_max_saved
            
            # Reload ISO artifact after potential recalibration so we get
            # the updated iso_min/iso_max and use_rf_scaler flag.
            iso_artifact_reloaded = joblib.load(os.path.join(model_path, 'iso_backbone.joblib'))
            if 'iso_min' in iso_artifact_reloaded:
                self.iso_min = iso_artifact_reloaded['iso_min']
                self.iso_max = iso_artifact_reloaded['iso_max']
                logger.info(f"✅ ISO bounds reloaded: min={self.iso_min:.6f}, max={self.iso_max:.6f}")
            # Flag: ISO expects RF-scaler-preprocessed inputs
            self.iso_use_rf_scaler = iso_artifact_reloaded.get('use_rf_scaler', False)
            if self.iso_use_rf_scaler:
                logger.info("✅ ISO will use RF scaler for input preprocessing")

            # Load Gradient Boosting meta-learner if available.
            # Try candidate filenames in order of preference.
            _meta_candidates = [
                'meta_learner.joblib',       # canonical name (written by retrain script)
                'meta_backbone.joblib',      # legacy name (may be corrupt on sklearn>=1.9)
                'meta_stack.joblib',         # older legacy name
            ]
            self.meta_model = None
            for _fname in _meta_candidates:
                meta_path = os.path.join(model_path, _fname)
                if not os.path.exists(meta_path):
                    continue
                try:
                    meta_artifact = joblib.load(meta_path)
                    if isinstance(meta_artifact, dict):
                        self.meta_model = meta_artifact['model']
                    else:
                        self.meta_model = meta_artifact
                    # Quick sanity check: must have predict_proba
                    import numpy as _np
                    _test = _np.array([[0.7, 0.3, 0.1]])
                    _p = self.meta_model.predict_proba(_test)
                    assert _p.shape[1] >= 2, "meta-learner must output >=2 classes"
                    logger.info(f"✅ Loaded Gradient Boosting meta-learner from {_fname}")
                    break
                except Exception as _e:
                    logger.warning(f"⚠️ Could not load meta-learner from {_fname}: {_e}")
                    self.meta_model = None
            if self.meta_model is None:
                logger.info("ℹ️ No usable meta-learner found, using RF+ISO weighted fusion only")
            
            # CRITICAL FIX: Add compatibility aliases for epoch_manager integration
            self.feature_cols = self.rf_feature_cols  # Alias for epoch_manager
            self.scaler = self.rf_scaler  # Alias for epoch_manager
            self.scaler_fitted = hasattr(self.rf_scaler, 'mean_') if self.rf_scaler else False
            
            self.models_loaded = True
            
            logger.info(f"✅ Loaded ML_MINOR enhanced models")
            logger.info(f"RF features: {len(self.rf_feature_cols)}")
            logger.info(f"Behavioral features: {len(self.behavioral_cols)}")
            logger.info(f"Scaler fitted: {self.scaler_fitted}")
            
            # Load Candidate v3 models (SHADOW mode)
            try:
                cand_possible_paths = [
                    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'candidate_v3')),
                    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'candidate_v3')),
                    os.path.abspath(os.path.join(os.getcwd(), 'models', 'candidate_v3'))
                ]
                cand_path = None
                for cp in cand_possible_paths:
                    if os.path.exists(cp) and os.path.isfile(os.path.join(cp, 'model_v3.joblib')):
                        cand_path = cp
                        break
                
                if cand_path:
                    import __main__
                    try:
                        from rl.train_detector_v3 import PlattCalibrator, DetectorFeatureExtractorV3, FEATURES_V3
                    except ImportError:
                        # Fallback import if running from different working dir
                        sys_path_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
                        if sys_path_root not in sys.path:
                            sys.path.insert(0, sys_path_root)
                        from rl.train_detector_v3 import PlattCalibrator, DetectorFeatureExtractorV3, FEATURES_V3
                    
                    if not hasattr(__main__, 'PlattCalibrator'):
                        __main__.PlattCalibrator = PlattCalibrator
                    
                    model_v3_file = os.path.join(cand_path, 'model_v3.joblib')
                    cal_v3_file = os.path.join(cand_path, 'calibrator_v3.joblib')
                    
                    with open(model_v3_file, 'rb') as f1, open(cal_v3_file, 'rb') as f2:
                        hasher = hashlib.sha256()
                        hasher.update(f1.read())
                        hasher.update(f2.read())
                        self.candidate_model_hash = hasher.hexdigest()
                    
                    self.candidate_model = joblib.load(model_v3_file)
                    self.candidate_calibrator = joblib.load(cal_v3_file)
                    
                    # Keep the assertion that P(honest) is column [:, 1]
                    assert list(self.candidate_model.classes_) == [0, 1] or self.candidate_model.classes_[1] == 1, (
                        f"Candidate v3 classes must have index 1 as P(honest), got {self.candidate_model.classes_}"
                    )
                    
                    features_json_path = os.path.join(cand_path, 'features.json')
                    if os.path.exists(features_json_path):
                        with open(features_json_path, 'r') as f:
                            f_data = json.load(f)
                            if isinstance(f_data, list):
                                self.candidate_features = f_data
                            elif isinstance(f_data, dict):
                                self.candidate_features = f_data.get('features', f_data.get('features_14', []))
                    if not self.candidate_features:
                        self.candidate_features = list(FEATURES_V3)
                        
                    self.candidate_v3_extractor = DetectorFeatureExtractorV3(history_window_size=self.history_window_size)
                    self.candidate_loaded = True
                    logger.info(f"✅ Loaded Candidate v3 model (12 scale-invariant features, hash={self.candidate_model_hash[:16]}...) in SHADOW mode from {cand_path}")
                else:
                    self.candidate_loaded = False
            except Exception as ce:
                logger.warning(f"Failed to load Candidate v3 model: {ce}; shadow scoring disabled")
                self.candidate_loaded = False
            
        except Exception as e:
            logger.error(f"❌ Failed to load enhanced models: {e}")
            logger.info("Will fall back to basic consensus")
    
    def calculate_candidate_score(self, features: Dict) -> Tuple[float, float]:
        """
        Compute Candidate v3 score in SHADOW mode for a single feature dictionary.
        
        Args:
            features: Dictionary containing feature values
            
        Returns:
            Tuple[float, float]: (p_honest_raw, calibrated_score)
            
        NOTE:
            In model_v3, class labels are [0, 1] where 0 = malicious, 1 = honest.
            The P(honest) probability is strictly at column index 1.
        """
        if not self.candidate_loaded or self.candidate_model is None:
            return 1.0, 1.0
        
        row = [float(features.get(col, 0.0)) for col in self.candidate_features]
        probs = self.candidate_model.predict_proba([row])
        
        # CRITICAL FIX: Column index 1 is P(honest), class 1.
        # Column index 0 is P(malicious), class 0.
        p_honest_raw = float(probs[0, 1])
        
        if self.candidate_calibrator is not None:
            calibrated = float(self.candidate_calibrator.predict(np.array([p_honest_raw]))[0])
        else:
            calibrated = p_honest_raw
            
        score = float(np.clip(calibrated, 0.0, 1.0))
        return p_honest_raw, score

    def update_node_reputation(self, node_id: str, trust_score: float):
        """Simple method to update node reputation from trust score"""
        try:
            # Store reputation
            self.reputation[node_id] = trust_score
            self.reputation_history[node_id].append(trust_score)
            
            # Get previous for logging continuity
            prev_val = self.ewma_reputations.get(node_id, trust_score)
            
            # Apply EWMA smoothing
            smoothed_reputation = self.apply_ewma_smoothing(node_id, trust_score)
            
            # Apply mitigation policy
            decision = self.apply_mitigation_policy(smoothed_reputation)
            self.mitigation_actions[node_id] = decision
            
            # Final Step: Persist this local update
            self.save_state()
            
            logger.debug(f"Reputation Continuity for {node_id}: {(prev_val or 0.0):.4f} (prev) -> {(smoothed_reputation or 0.0):.4f} (new)")
            
        except Exception as e:
            logger.error(f"Error updating reputation for {node_id}: {e}")
    
    def apply_mitigation_policy(self, reputation_score: float, node_id: Optional[str] = None) -> MitigationDecision:
        """Apply 4-tier mitigation policy from ML_MINOR based on smoothed ML reputation"""
        # Ablation hook: NoMitigation (A5 / A8)
        if os.getenv("ABLATION_NO_MITIGATION", "0") == "1" or os.getenv("ABLATION_CONFIG", "") in ("A5", "A8"):
            return MitigationDecision(status="HEALTHY", action="ALLOW", shard="PRIMARY")

        effective_score = reputation_score
        if effective_score > self.HEALTHY_T:
            return MitigationDecision(status="HEALTHY", action="ALLOW", shard="PRIMARY")
        elif effective_score > self.SUSPICIOUS_T:
            return MitigationDecision(status="SUSPICIOUS", action="WARN", shard="MONITORING")
        elif effective_score > self.FAULTY_T:
            return MitigationDecision(status="FAULTY", action="QUARANTINE", shard="QUARANTINE")
        else:
            return MitigationDecision(status="MALICIOUS", action="SLASHED", shard="SLASHED")
    
    def normalize_0_1(self, arr: np.ndarray, mn: float, mx: float) -> np.ndarray:
        """Normalize array to 0-1 range"""
        return (arr - mn) / (mx - mn + 1e-12)

    def calculate_batch_reputation(self, features_list: List[Dict]) -> List[float]:
        """Vectorized batch reputation calculation for high performance"""
        self.last_batch_scores = {}
        if not features_list:
            return []
        
        # Ablation hook: NoML (A4 / A8) - fixed neutral P(honest)=1.0
        if os.getenv("ABLATION_NO_ML", "0") == "1" or os.getenv("ABLATION_CONFIG", "") in ("A4", "A8"):
            for feat in features_list:
                _nid = feat.get('node_id') or feat.get('node_address')
                if _nid:
                    self.anomaly_probabilities[_nid] = 0.0
            return [1.0] * len(features_list)
        
        try:
            # 1. Prepare RF Feature Matrix
            rf_data = []
            for feat in features_list:
                row = [float(feat.get(col, 0.0)) for col in self.rf_feature_cols]
                rf_data.append(row)
            
            rf_matrix = np.array(rf_data)
            if hasattr(self.rf_scaler, 'mean_'):
                rf_scaled = self.rf_scaler.transform(rf_matrix)
            else:
                rf_scaled = rf_matrix
            
            # Batch RF Prediction
            # FIX: class 0 = HONEST (high-trust), class 1 = MALICIOUS.
            # We want P(honest) as the reputation signal, so use column 0.
            rf_all_probs = self.rf_model.predict_proba(rf_scaled)
            honest_class_idx = list(self.rf_model.classes_).index(0) if 0 in self.rf_model.classes_ else 0
            rf_probs = rf_all_probs[:, honest_class_idx]
            
            # 2. Prepare ISO Feature Matrix
            iso_data = []
            for feat in features_list:
                row = [float(feat.get(col, 0.0)) for col in self.behavioral_cols]
                iso_data.append(row)
            
            iso_matrix = np.array(iso_data)
            # If use_rf_scaler flag is set, preprocess ISO inputs with the RF scaler
            # (extract the 6 behavioral columns from the full 8-feature RF-scaled matrix)
            if self.iso_use_rf_scaler and hasattr(self.rf_scaler, 'mean_'):
                # Re-scale the full RF matrix and pick ISO columns (indices 0,1,2,5,6,7)
                iso_matrix_scaled = rf_scaled[:, [0, 1, 2, 5, 6, 7]]
            elif self.iso_scaler and hasattr(self.iso_scaler, 'mean_'):
                iso_matrix_scaled = self.iso_scaler.transform(iso_matrix)
            else:
                iso_matrix_scaled = iso_matrix
                
            # Batch ISO Prediction
            iso_scores = -self.iso_model.decision_function(iso_matrix_scaled)
            iso_norms = np.clip((iso_scores - self.iso_min) / (self.iso_max - self.iso_min + 1e-12), 0.0, 1.0)
            
            for i, feat in enumerate(features_list):
                node_id = feat.get('node_id') or feat.get('node_address')
                if node_id:
                    self.anomaly_probabilities[node_id] = float(iso_norms[i])
            
            # Extract previous reputations and graph anomaly scores.
            # graph_anomaly_scores is a direct anomaly signal [0,1] (higher = more anomalous),
            # pre-computed by compute_graph_anomaly_scores() each epoch.
            # Fall back to 0.5 (neutral) for nodes not yet in the interaction graph.
            prev_reps = []
            graph_trusts = []
            graph_anomalies = []
            for feat in features_list:
                node_id = feat.get('node_id') or feat.get('node_address')
                prev_reps.append(self.ewma_reputations.get(node_id, 0.95))
                graph_trusts.append(self.graph_trust_scores.get(node_id, 0.95))
                graph_anomalies.append(self.graph_anomaly_scores.get(node_id, 0.5))
                
            prev_reps      = np.array(prev_reps)
            graph_trusts   = np.array(graph_trusts)
            graph_anomalies = np.array(graph_anomalies)
            
            # Keep the raw fusion inputs per node so the epoch log can show
            # rf_prob_honest / iso_norm / graph_anomaly next to the final score.
            self.last_batch_scores = {}
            for i, feat in enumerate(features_list):
                _nid = feat.get('node_id') or feat.get('node_address')
                if _nid:
                    self.last_batch_scores[_nid] = {
                        'rf_prob_honest': float(rf_probs[i]),
                        'iso_norm': float(iso_norms[i]),
                        'graph_anomaly': float(graph_anomalies[i]),
                    }
            
            # 3. Fusion (Vectorized)
            if self.meta_model is not None:
                # Use graph_anomaly_scores directly as the 3rd feature —
                # the meta-learner was trained on [rf_prob_honest, iso_norm, graph_anomaly]
                # where graph_anomaly is a direct [0,1] anomaly score (higher = more suspicious).
                meta_input = np.column_stack((rf_probs, iso_norms, graph_anomalies))
                meta_probs = self.meta_model.predict_proba(meta_input)
                # classes[0]=honest, classes[1]=malicious
                # Use column 0 = P(honest) as reputation score
                reputations = meta_probs[:, 0] if meta_probs.shape[1] > 1 else meta_probs[:, 0]
            else:
                iso_reps = 1.0 - iso_norms
                # Weighted fusion fallback (no meta-learner):
                # Use (1 - graph_anomaly) as the graph-trust signal so that
                # anomalous nodes are penalised consistently with graph_trust_scores.
                graph_trust_signal = 1.0 - graph_anomalies
                reputations = (self.w1 * prev_reps) + (self.w2 * graph_trust_signal) + (self.w3 * rf_probs) + (self.w4 * iso_reps)
            
            return np.clip(reputations, 0.0, 1.0).tolist()
            
        except Exception as e:
            logger.error(f"Error in batch reputation calculation: {e}")
            return [0.5] * len(features_list)
    
    def calculate_enhanced_reputation(self, features: Dict, node_id: Optional[str] = None) -> float:
        """Calculate enhanced reputation using ML models"""
        # Ablation hook: NoML (A4 / A8) - fixed neutral P(honest)=1.0
        if os.getenv("ABLATION_NO_ML", "0") == "1" or os.getenv("ABLATION_CONFIG", "") in ("A4", "A8"):
            if node_id:
                self.anomaly_probabilities[node_id] = 0.0
            return 1.0

        try:
            # Debug: Log the features being passed
            logger.debug(f"Features passed to ML model: {features}")

            if node_id is None:
                node_id = features.get('node_id') or features.get('node_address')

            # Validate required features to avoid silent garbage input
            missing_rf = [c for c in self.rf_feature_cols if c not in features]
            missing_beh = [c for c in self.behavioral_cols if c not in features]
            if missing_rf or missing_beh:
                logger.error(f"Missing required features (rf={missing_rf}, behavioral={missing_beh})")
                return 0.5
            
            # Prepare RF features
            rf_features = []
            for col in self.rf_feature_cols:
                val = features.get(col, 0.0)
                rf_features.append(float(val))
            
            logger.debug(f"RF features prepared: {rf_features}")
            logger.debug(f"Expected RF features: {self.rf_feature_cols}")
            
            # Scale RF features
            rf_input = np.array(rf_features).reshape(1, -1)
            
            # CRITICAL FIX: Check if scaler is properly fitted from trained artifact
            if not hasattr(self.rf_scaler, 'mean_'):
                logger.error("❌ RF scaler not fitted - predictions will be invalid!")
                logger.error("   The scaler should be loaded from the trained model artifact.")
                logger.error("   Falling back to unscaled features (accuracy will suffer).")
                rf_scaled = rf_input  # Use unscaled as fallback
            else:
                # CRITICAL FIX: Use transform() NOT fit_transform() - scaler is already trained
                rf_scaled = self.rf_scaler.transform(rf_input)
            
            logger.debug(f"RF features scaled: {rf_scaled}")
            
            # Get RF probability
            # FIX: class 0 = HONEST, class 1 = MALICIOUS. Use P(honest) = class 0 probability.
            rf_all = self.rf_model.predict_proba(rf_scaled)
            honest_idx = list(self.rf_model.classes_).index(0) if 0 in self.rf_model.classes_ else 0
            rf_prob = float(rf_all[:, honest_idx][0])
            logger.debug(f"RF probability (honest): {rf_prob}")
            
            # Prepare behavioral features for Isolation Forest
            beh_features = []
            for col in self.behavioral_cols:
                val = features.get(col, 0.0)
                beh_features.append(float(val))
            
            logger.debug(f"Behavioral features prepared: {beh_features}")
            
            # Scale behavioral features
            beh_input = np.array(beh_features).reshape(1, -1)
            
            # ISO scaler must come from trained artifact; do not fit on dummy data.
            # If use_rf_scaler flag is set, extract ISO columns from already-scaled RF input.
            if self.iso_use_rf_scaler and hasattr(self.rf_scaler, 'mean_'):
                # rf_scaled is (1, 8); ISO cols are indices 0,1,2,5,6,7
                beh_scaled = rf_scaled[:, [0, 1, 2, 5, 6, 7]]
            elif self.iso_scaler is not None:
                if not hasattr(self.iso_scaler, 'mean_'):
                    logger.error("❌ ISO scaler not fitted - skipping behavioral scaling")
                    beh_scaled = beh_input
                else:
                    beh_scaled = self.iso_scaler.transform(beh_input)
            else:
                beh_scaled = beh_input  # Skip scaling if no scaler
            
            # Get Isolation Forest score (normalized)
            iso_score = float(-self.iso_model.decision_function(beh_scaled)[0])
            logger.debug(f"ISO score: {iso_score}")
            
            # Normalize ISO score using trained bounds
            iso_norm = float(np.clip((iso_score - self.iso_min) / (self.iso_max - self.iso_min + 1e-12), 0.0, 1.0))
            logger.debug(f"ISO normalized: {iso_norm}")
            if node_id:
                self.anomaly_probabilities[node_id] = iso_norm
            
            # Get previous reputation and graph anomaly score.
            # graph_anomaly_scores holds the direct peer-deviation anomaly [0,1]
            # computed by compute_graph_anomaly_scores() before each batch inference.
            # Neutral fallback 0.5 for nodes not yet in the interaction graph.
            prev_rep     = self.ewma_reputations.get(node_id, 0.95)
            graph_trust  = self.graph_trust_scores.get(node_id, 0.95)
            graph_anomaly = self.graph_anomaly_scores.get(node_id, 0.5)
            
            # Fusion approach: Use meta-learner if available, otherwise weighted fusion
            if self.meta_model is not None:
                # Use graph_anomaly directly as the 3rd feature —
                # consistent with how the meta-learner was trained:
                #   [rf_prob_honest, iso_anomaly_norm, graph_anomaly]
                meta_features = np.array([[rf_prob, iso_norm, graph_anomaly]])
                meta_proba = self.meta_model.predict_proba(meta_features)[0]
                # classes[0]=honest, classes[1]=malicious
                # Column 0 = P(honest) — use directly as reputation (higher = more trusted)
                reputation = meta_proba[0]
                logger.debug(f"Meta-learner reputation: {reputation}  (graph_anomaly={graph_anomaly:.3f})")
            else:
                # Weighted Fusion Formula
                # FinalTrust = w1 * ReputationScore + w2 * GraphTrustScore + w3 * RandomForestTrust + w4 * IsolationForestTrust
                # Convert graph_anomaly back to a trust signal for weighted fusion
                graph_trust_signal = 1.0 - graph_anomaly
                reputation = (self.w1 * prev_rep) + (self.w2 * graph_trust_signal) + (self.w3 * rf_prob) + (self.w4 * (1.0 - iso_norm))
                logger.debug(f"Weighted Fusion reputation: {reputation}")
            
            reputation = float(np.clip(reputation, 0.0, 1.0))
            logger.debug(f"Final reputation: {reputation}")
            
            return reputation
            
        except Exception as e:
            logger.error(f"Error calculating enhanced reputation: {e}")
            return 0.5
    
    def apply_ewma_smoothing(self, node_id: str, current_reputation: float) -> float:
        """Apply EWMA smoothing to reputation starting from neutral prior (1.0)"""
        # Ablation hook: NoEWMA (A6 / A8) - alpha = 1.0 (no smoothing)
        if os.getenv("ABLATION_NO_EWMA", "0") == "1" or os.getenv("ABLATION_CONFIG", "") in ("A6", "A8"):
            self.ewma_reputations[node_id] = current_reputation
            return current_reputation

        prior = self.ewma_reputations.get(node_id, 1.0)
        ewma_rep = self.alpha * current_reputation + (1.0 - self.alpha) * prior
        self.ewma_reputations[node_id] = ewma_rep
        return ewma_rep
    
    async def calculate_enhanced_reputation_async(self, features: Dict) -> float:
        """Async wrapper for calculate_enhanced_reputation to avoid blocking event loop"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.calculate_enhanced_reputation, features)
    
    async def evaluate_node_async(self, node_id: str, features: Dict) -> Tuple[float, MitigationDecision]:
        """Async wrapper for evaluate_node to avoid blocking event loop"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.evaluate_node, node_id, features)
    
    def evaluate_node(self, node_id: str, features: Dict) -> Tuple[float, MitigationDecision]:
        """Evaluate node and return reputation with mitigation decision"""
        # Calculate raw reputation
        raw_reputation = self.calculate_enhanced_reputation(features, node_id)
        
        # Apply EWMA smoothing
        smoothed_reputation = self.apply_ewma_smoothing(node_id, raw_reputation)
        
        # Store reputation
        self.reputation[node_id] = smoothed_reputation
        self.reputation_history[node_id].append(smoothed_reputation)
        
        # Apply mitigation policy
        decision = self.apply_mitigation_policy(smoothed_reputation, node_id)
        self.mitigation_actions[node_id] = decision
        
        return smoothed_reputation, decision

    def extract_features_from_report(self, report: Dict, majority_verdicts: Optional[Dict[str, bool]] = None) -> Dict:
        """
        Extract features from a single monitoring report.
        Computes both RIPE Atlas features and the 11 correct features for ML model.
        """
        # Default features if report is incomplete (in MILLISECONDS)
        # The trained artifacts (models/rf_backbone.joblib scaler mean
        # avg_latency=45.15, latency_var=159.8) and the documentation both
        # define the feature domain as milliseconds - never convert to seconds.
        features = {
            # 8 RIPE Atlas features (in milliseconds)
            'avg_latency': 150.0,
            'latency_var': 100.0,
            'std_latency': 10.0,
            'skewness': 0.0,
            'kurtosis': 0.0,
            'p95_latency': 180.0,
            'max_latency': 200.0,
            'failure_rate': 0.0,
            
            # 11 Correct features
            'peer_agreement_rate': 0.95,
            'ssl_accuracy': 0.95,
            'avg_rt_error': 0.05,
            'report_consistency': 0.95,
            'sudden_change_score': 0.05,
            'uptime_deviation': 0.05,
            'rt_consistency': 0.95,
            'itt_jitter': 0.05,
            'accuracy': 0.95,
            'false_positive_rate': 0.02,
            'false_negative_rate': 0.02,
        }
        
        # Extract node_id to track history
        node_id = report.get('node_id') or report.get('node_address', 'unknown')
        
        # Get current latency and failure status.
        # A serialized MonitoringReport carries is_reachable/status_code/response_ms.
        # 'status'/'http_status' are monitor-dict keys and do NOT exist on reports,
        # so checking them made every report look like a failure (failure_rate=1.0).
        raw_latency = report.get('response_ms', report.get('response_time_ms', -1))
        current_latency = float(raw_latency) if raw_latency is not None else -1.0
        status_code = report.get('status_code')
        if status_code is None:
            status_code = report.get('http_status')
        try:
            status_code = int(status_code) if status_code is not None else 0
        except (TypeError, ValueError):
            status_code = 0
        is_reachable = report.get('is_reachable')
        if is_reachable is None:
            is_reachable = report.get('status') != 'error'
        is_failure = (not is_reachable or
                      status_code == 0 or
                      current_latency < 0)
        
        # Update history buffers
        if current_latency >= 0:
            self.node_latency_history[node_id].append(current_latency)
            if len(self.node_latency_history[node_id]) > self.history_window_size:
                self.node_latency_history[node_id].pop(0)
        
        self.node_failure_history[node_id].append(1 if is_failure else 0)
        if len(self.node_failure_history[node_id]) > self.history_window_size:
            self.node_failure_history[node_id].pop(0)
            
        ssl_valid = report.get('ssl_valid', True)
        self.node_ssl_history[node_id].append(1 if ssl_valid else 0)
        if len(self.node_ssl_history[node_id]) > self.history_window_size:
            self.node_ssl_history[node_id].pop(0)
            
        timestamp = report.get('timestamp') or time.time()
        self.node_report_times[node_id].append(timestamp)
        if len(self.node_report_times[node_id]) > self.history_window_size:
            self.node_report_times[node_id].pop(0)
            
        url = report.get('url')
        if majority_verdicts and url in majority_verdicts:
            agreed = (is_reachable == majority_verdicts[url])
        else:
            agreed = True
            
        self.node_agreement_history[node_id].append(1 if agreed else 0)
        if len(self.node_agreement_history[node_id]) > self.history_window_size:
            self.node_agreement_history[node_id].pop(0)
        
        # Get history lists
        latencies = self.node_latency_history[node_id]
        failures = self.node_failure_history[node_id]
        ssls = self.node_ssl_history[node_id]
        agreements = self.node_agreement_history[node_id]
        timestamps = self.node_report_times[node_id]
        
        if len(latencies) > 0:
            latency_array = np.array(latencies)
            avg_lat = float(np.mean(latency_array))
            
            # Keep MILLISECONDS - matches the trained scaler/artifacts
            features['avg_latency'] = avg_lat
            features['latency_var'] = float(np.var(latency_array))
            features['std_latency'] = float(np.std(latency_array))
            
            if len(latencies) >= 3:
                mean = np.mean(latency_array)
                std = np.std(latency_array)
                if std > 0:
                    features['skewness'] = float(np.mean(((latency_array - mean) / std) ** 3))
            
            if len(latencies) >= 4:
                mean = np.mean(latency_array)
                std = np.std(latency_array)
                if std > 0:
                    features['kurtosis'] = float(np.mean(((latency_array - mean) / std) ** 4) - 3)
            
            features['p95_latency'] = float(np.percentile(latency_array, 95))
            features['max_latency'] = float(np.max(latency_array))
            
            features['rt_consistency'] = float(max(0.0, 1.0 - (np.std(latency_array) / (avg_lat + 1e-9))))
            features['sudden_change_score'] = float(min(1.0, abs(current_latency - avg_lat) / (avg_lat + 1e-9)))
 
        if len(failures) > 0:
            fail_rate = float(np.mean(failures))
            features['failure_rate'] = fail_rate
            features['uptime_deviation'] = fail_rate
            
        if len(ssls) > 0:
            features['ssl_accuracy'] = float(np.mean(ssls))
            
        if len(agreements) > 0:
            agreement_rate = float(np.mean(agreements))
            features['peer_agreement_rate'] = agreement_rate
            features['accuracy'] = agreement_rate
            
            false_reports = 1.0 - agreement_rate
            features['false_positive_rate'] = float(false_reports * fail_rate) if len(failures) > 0 else 0.0
            features['false_negative_rate'] = float(false_reports * (1.0 - fail_rate)) if len(failures) > 0 else 0.0
            
        # avg_rt_error expects comparison in milliseconds, and avg_latency is ms
        features['avg_rt_error'] = float(min(1.0, abs(features['avg_latency'] - 150.0) / 1000.0))
        
        if len(timestamps) > 1:
            diffs = np.diff(timestamps)
            jitter = float(np.std(diffs))
            features['itt_jitter'] = float(min(1.0, jitter / 60.0))
            features['report_consistency'] = float(np.mean(diffs < 120))
            
        return features      
        return features
    
    def _extract_features_from_reports(self, reports: List[Dict]) -> Dict[str, Dict]:
        """
        Internal method: Extract features from multiple reports per node
        """
        node_features = {}
        
        # Group reports by node
        reports_by_node = defaultdict(list)
        for report in reports:
            node_id = report.get('node_id') or report.get('node_address', 'unknown')
            reports_by_node[node_id].append(report)
            
        # Compute majority verdicts for URLs in this epoch
        majority_verdict_by_url = {}
        reports_by_url = defaultdict(list)
        for r in reports:
            url = r.get('url')
            if url:
                reports_by_url[url].append(r)
        for url, url_reports in reports_by_url.items():
            votes = [1 if r.get('is_reachable', True) else 0 for r in url_reports]
            majority_verdict_by_url[url] = (np.mean(votes) >= 0.5) if votes else True

        # Extract features for each node
        for node_id, node_reports in reports_by_node.items():
            # Process each report to update history
            latest_features = {}
            for report in node_reports:
                latest_features = self.extract_features_from_report(report, majority_verdict_by_url)
            
            node_features[node_id] = latest_features
        
        return node_features
    
    def extract_features_from_reports(self, reports: List[Dict]) -> pd.DataFrame:
        """
        Extract features from multiple reports and return DataFrame (plural - for epoch_manager)
        Uses the internal _extract_features_from_reports method for consistency
        
        Args:
            reports: List of monitoring reports
            
        Returns:
            DataFrame with 8 RIPE Atlas features per node
        """
        if not reports:
            return pd.DataFrame()
        
        # Use internal method to extract features
        node_features = self._extract_features_from_reports(reports)
        
        # Convert to DataFrame
        features_list = []
        for node_id, features in node_features.items():
            feature_row = features.copy()
            feature_row['node_id'] = node_id
            features_list.append(feature_row)
        
        df = pd.DataFrame(features_list)
        return df
    
    def process_consensus_round(self, epoch_id: str, reports: List[Dict]) -> Dict:
        """Process consensus round with enhanced ML evaluation (legacy compatibility method)"""
        # CRITICAL FIX: Add compatibility alias - this is called by some legacy code
        # Delegate to the main process_epoch_consensus method
        return self.process_epoch_consensus(int(epoch_id) if isinstance(epoch_id, str) and epoch_id.isdigit() else epoch_id, reports)
    
    def process_epoch_consensus(self, epoch_id: int, reports: List[Dict]) -> Dict:
        """
        Process epoch consensus using ML models - MAIN CONSENSUS METHOD
        This is called by epoch_manager to evaluate all reports for an epoch
        """
        logger.info(f"🚀 STARTING SHARDED CONSENSUS for epoch {epoch_id}")

        # Trigger interaction graph update and calculate graph trust scores.
        # Each stage is timed separately so the node log shows the per-call
        # cost of the graph anomaly component on real reports.
        _t_graph_update_start = time.time()
        self._update_interaction_graph(reports)
        _t_graph_update_ms = (time.time() - _t_graph_update_start) * 1000.0
        _t_graph_trust_start = time.time()
        self.graph_trust_scores = self._calculate_graph_trust_scores()
        _t_graph_trust_ms = (time.time() - _t_graph_trust_start) * 1000.0
        logger.info(
            "GRAPH_TIMING node=%s epoch=%s n_reports=%d graph_update_ms=%.3f graph_trust_ms=%.3f",
            self.node_id, epoch_id, len(reports),
            _t_graph_update_ms, _t_graph_trust_ms,
        )
        logger.info(f"Updated interaction graph and calculated Graph Trust Scores: {self.graph_trust_scores}")

        # Compute per-epoch peer-deviation anomaly scores for every reporting node.
        # This must run BEFORE calculate_batch_reputation so the scores are ready.
        _all_senders = list({
            r.get("node_address") or r.get("sender_id") or r.get("node_id") or r.get("received_from")
            for r in reports
            if r.get("node_address") or r.get("sender_id") or r.get("node_id") or r.get("received_from")
        })
        _t_graph_anom_start = time.time()
        self.compute_graph_anomaly_scores(_all_senders, reports)
        _t_graph_anom_ms = (time.time() - _t_graph_anom_start) * 1000.0
        logger.info(
            "GRAPH_TIMING node=%s epoch=%s n_senders=%d graph_anomaly_ms=%.3f",
            self.node_id, epoch_id, len(_all_senders), _t_graph_anom_ms,
        )
        logger.info(
            "Peer-deviation anomaly scores computed for %d nodes: %s",
            len(self.graph_anomaly_scores),
            {k: round(v, 3) for k, v in self.graph_anomaly_scores.items()},
        )

        results = {
            'epoch_id': epoch_id,
            'engine_type': 'ML_Enhanced_Sharding',
            'reputations': {},
            'ewma_reputations': {},
            'mitigation_actions': {},
            'shadow_candidate_scores': {},
            'shard_distribution': {
                'PRIMARY': 0,
                'MONITORING': 0,
                'QUARANTINE': 0,
                'SLASHED': 0
            },
            'alpha': self.alpha,
            'processing_time_ms': 0
        }
        
        start_time = time.time()
        
        # Group reports by sender for proper evaluation
        reports_by_sender = {}
        for r in reports:
            sender = r.get("node_address") or r.get("sender_id") or r.get("node_id") or r.get("received_from")
            if sender:
                reports_by_sender.setdefault(sender, []).append(r)
        
        # Assign nodes to shards based on CURRENT reputation
        current_shards = {
            'PRIMARY': [],
            'MONITORING': [],
            'QUARANTINE': [],
            'SLASHED': []
        }
        
        for sender_id in reports_by_sender.keys():
            rep = self.ewma_reputations.get(sender_id, 0.90)
            if rep > self.HEALTHY_T:
                current_shards['PRIMARY'].append(sender_id)
            elif rep > self.SUSPICIOUS_T:
                current_shards['MONITORING'].append(sender_id)
            elif rep > self.FAULTY_T:
                current_shards['QUARANTINE'].append(sender_id)
            else:
                current_shards['SLASHED'].append(sender_id)
        
        logger.info(f"Shard assignments: {[(k, len(v)) for k, v in current_shards.items()]}")
        
        # High Performance Pass 1: Extract features for ALL nodes
        all_node_ids = list(reports_by_sender.keys())
        node_features_dict = self._extract_features_from_reports(reports)
        
        features_to_predict = []
        for sender_id in all_node_ids:
            features = node_features_dict.get(sender_id, {}).copy()
            features['collusion_score'] = 0.0
            features['node_id'] = sender_id  # Set node_id for calculate_batch_reputation
            features_to_predict.append(features)
        
        # High Performance Pass 2: Batch Predict reputations (Vectorized)
        _t_batch_start = time.time()
        batch_reputations = self.calculate_batch_reputation(features_to_predict)
        _t_batch_ms = (time.time() - _t_batch_start) * 1000.0
        logger.info(
            "GRAPH_TIMING node=%s epoch=%s n_nodes=%d batch_reputation_ms=%.3f",
            self.node_id, epoch_id, len(all_node_ids), _t_batch_ms,
        )
        
        # Model hash check: inspect report metadata for peer candidate model hashes
        if self.candidate_loaded and self.candidate_model_hash:
            for r in reports:
                sender = r.get("node_address") or r.get("node_id") or r.get("sender_id") or "unknown"
                meta = r.get("metadata")
                peer_hash = None
                if isinstance(meta, dict):
                    peer_hash = meta.get("model_hash")
                elif r.get("model_hash"):
                    peer_hash = r.get("model_hash")
                if peer_hash and peer_hash != self.candidate_model_hash:
                    logger.warning(
                        "MODEL_HASH_MISMATCH: Peer %s model hash %s does not match local candidate hash %s (shadow mode)",
                        sender, peer_hash, self.candidate_model_hash
                    )

        # Candidate v3 in SHADOW mode: compute scores alongside shipped pipeline (do NOT use for decisions)
        cand_scores_by_node = {}
        if self.candidate_loaded and self.candidate_model is not None and all_node_ids:
            try:
                if self.candidate_v3_extractor is None:
                    try:
                        from rl.train_detector_v3 import DetectorFeatureExtractorV3
                    except ImportError:
                        sys_path_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
                        if sys_path_root not in sys.path:
                            sys.path.insert(0, sys_path_root)
                        from rl.train_detector_v3 import DetectorFeatureExtractorV3
                    self.candidate_v3_extractor = DetectorFeatureExtractorV3(history_window_size=self.history_window_size)

                v3_features = self.candidate_v3_extractor.extract_epoch_features(reports)

                cand_matrix = []
                for sender_id in all_node_ids:
                    f_dict = v3_features.get(sender_id, {})
                    cand_matrix.append([float(f_dict.get(c, 0.0)) for c in self.candidate_features])
                
                cand_probs = self.candidate_model.predict_proba(cand_matrix)
                # CRITICAL: Keep assertion that P(honest) is column [:, 1]
                assert self.candidate_model.classes_[1] == 1, "P(honest) must be column index 1"
                cand_p_honest = cand_probs[:, 1]
                if self.candidate_calibrator is not None:
                    cand_calibrated = self.candidate_calibrator.predict(cand_p_honest)
                else:
                    cand_calibrated = cand_p_honest
                
                for idx, sender_id in enumerate(all_node_ids):
                    c_val = float(np.clip(cand_calibrated[idx], 0.0, 1.0))
                    p_h = float(cand_p_honest[idx])

                    # Update shadow EWMA state (alpha=0.30, T_S=0.60)
                    if sender_id not in self.shadow_ewma_reputations:
                        shadow_ewma = c_val
                    else:
                        shadow_ewma = (0.30 * c_val) + (0.70 * self.shadow_ewma_reputations[sender_id])
                    self.shadow_ewma_reputations[sender_id] = shadow_ewma

                    # Hypothetical tier at alpha=0.30, T_S=0.60
                    if shadow_ewma > 0.60:
                        hypothetical_tier = "PRIMARY"
                    elif shadow_ewma > 0.20:
                        hypothetical_tier = "QUARANTINE"
                    else:
                        hypothetical_tier = "SLASHED"

                    cand_scores_by_node[sender_id] = {
                        "p_honest": p_h,
                        "score": c_val,
                        "shadow_ewma": shadow_ewma,
                        "hypothetical_tier": hypothetical_tier
                    }
                    self.shadow_candidate_scores[sender_id] = c_val
            except Exception as ce:
                logger.warning(f"Error computing Candidate v3 shadow scores: {ce}")

        # High Performance Pass 3: Apply smoothing and policies
        for i, sender_id in enumerate(all_node_ids):
            reputation = batch_reputations[i]
            
            # Apply EWMA smoothing
            smoothed_rep = self.apply_ewma_smoothing(sender_id, reputation)
            
            # Update internal state
            self.reputation[sender_id] = smoothed_rep
            self.reputation_history[sender_id].append(smoothed_rep)
            
            # Apply mitigation: if DECENWATCH_ACT_ON_CANDIDATE is true (tests only), use candidate; otherwise shipped pipeline
            act_on_cand = bool(getattr(self, "act_on_candidate", False) or os.getenv("DECENWATCH_ACT_ON_CANDIDATE", "false").lower() in ("true", "1"))
            if act_on_cand and self.candidate_loaded and sender_id in self.shadow_ewma_reputations:
                cand_ewma = self.shadow_ewma_reputations[sender_id]
                mitigation = self.apply_mitigation_policy(cand_ewma, sender_id)
            else:
                mitigation = self.apply_mitigation_policy(smoothed_rep, sender_id)
            self.mitigation_actions[sender_id] = mitigation
            
            # Record shadow history (last 60 epochs per node)
            _cand_info = cand_scores_by_node.get(sender_id, {})
            hist_entry = {
                "epoch_id": epoch_id,
                "shipped_score": float(reputation),
                "shipped_ewma": float(smoothed_rep),
                "shadow_candidate_score": float(_cand_info.get("score", float("nan"))),
                "shadow_ewma": float(_cand_info.get("shadow_ewma", float("nan"))),
                "hypothetical_tier": _cand_info.get("hypothetical_tier", mitigation.shard),
            }
            self.shadow_history[sender_id].append(hist_entry)
            if len(self.shadow_history[sender_id]) > 60:
                self.shadow_history[sender_id] = self.shadow_history[sender_id][-60:]
            
            # Per-node fusion inputs + final score (evidence trail for the
            # rf_prob_honest / iso_norm -> reputation -> tier pipeline)
            _sc = self.last_batch_scores.get(sender_id, {})
            logger.info(
                "ML_SCORES epoch=%s node=%s rf_prob_honest=%.4f iso_norm=%.4f "
                "graph_anomaly=%.4f raw_rep=%.4f ewma_rep=%.4f tier=%s action=%s",
                epoch_id, sender_id,
                _sc.get('rf_prob_honest', float('nan')),
                _sc.get('iso_norm', float('nan')),
                _sc.get('graph_anomaly', float('nan')),
                reputation, smoothed_rep,
                mitigation.shard, mitigation.action,
            )
            if _cand_info:
                logger.info(
                    "SHADOW_EVAL epoch=%s node=%s shipped_score=%.4f candidate_v3_score=%.4f candidate_score=%.4f (cand_p_honest=%.4f) shadow_ewma=%.4f hypothetical_tier=%s",
                    epoch_id, sender_id, reputation,
                    _cand_info.get("score", float("nan")),
                    _cand_info.get("score", float("nan")),
                    _cand_info.get("p_honest", float("nan")),
                    _cand_info.get("shadow_ewma", float("nan")),
                    _cand_info.get("hypothetical_tier", "UNKNOWN")
                )
            
            # Store in results
            results['reputations'][sender_id] = smoothed_rep
            results['ewma_reputations'][sender_id] = smoothed_rep
            results['mitigation_actions'][sender_id] = {
                'status': mitigation.status,
                'action': mitigation.action,
                'shard': mitigation.shard
            }
            results['shard_distribution'][mitigation.shard] += 1
            
        results['shadow_candidate_scores'] = self.shadow_candidate_scores.copy()
        results['shadow_ewma_reputations'] = self.shadow_ewma_reputations.copy()
        results['shadow_details'] = cand_scores_by_node.copy()
        results['metadata'] = {'model_hash': self.candidate_model_hash}
        results['processing_time_ms'] = (time.time() - start_time) * 1000
        
        # --- HUMAN READABLE SUMMARY ---
        healthy = results['shard_distribution'].get('PRIMARY', 0)
        warning = results['shard_distribution'].get('MONITORING', 0)
        faulty = results['shard_distribution'].get('QUARANTINE', 0)
        slashed = results['shard_distribution'].get('SLASHED', 0)
        
        logger.info("=" * 60)
        logger.info(f"📊 EPOCH {results.get('epoch_id', '???')} NETWORK HEALTH")
        logger.info(f"   [✅ Healthy: {healthy}]  [⚠️ Warning: {warning}]  [🚫 Faulty: {faulty}]  [💀 Slashed: {slashed}]")
        logger.info(f"   ⏱️  Processed {len(all_node_ids)} nodes in {results['processing_time_ms']:.1f}ms")
        logger.info("=" * 60)
        
        # Final Step: Persist state after each epoch
        self.save_state()
        
        return results

    def _update_collusion_graph(self, reports: List[Dict]):
        """Update the collusion detection graph based on reports"""
        # Group reports by URL to find agreement patterns
        reports_by_url = {}
        for r in reports:
            url = r.get("url")
            if url:
                reports_by_url.setdefault(url, []).append(r)
        
        for url, url_reports in reports_by_url.items():
            for i in range(len(url_reports)):
                for j in range(i + 1, len(url_reports)):
                    node_i = url_reports[i].get("node_address")
                    node_j = url_reports[j].get("node_address")
                    
                    if node_i and node_j and node_i != node_j:
                        vote_i = url_reports[i].get("is_reachable")
                        vote_j = url_reports[j].get("is_reachable")
                        
                        if vote_i == vote_j:
                            # Agreement edge
                            if self.graph.has_edge(node_i, node_j):
                                self.graph[node_i][node_j]['weight'] += 1
                            else:
                                self.graph.add_edge(node_i, node_j, weight=1)
    
    def _detect_collusion(self, node_id: str, reports: List[Dict]) -> float:
        """Detect collusion for a specific node"""
        if node_id not in self.graph:
            return 0.0
        
        # Use PageRank or centralities for collusion detection
        try:
            centrality = nx.degree_centrality(self.graph).get(node_id, 0.0)
            return min(centrality * 2.0, 1.0)
        except:
            return 0.0

    def _update_interaction_graph(self, reports: List[Dict]):
        """
        Update the P2P interaction graph.
        Nodes represent blockchain participants.
        Edges represent communication or validation interactions.
        Edge weights represent frequency and node reputations.
        """
        if not hasattr(self, 'graph') or self.graph is None:
            self.graph = nx.DiGraph()
            
        # Group reports by monitored URL
        reports_by_url = {}
        for r in reports:
            sender = r.get("node_address") or r.get("node_id") or r.get("sender_id") or r.get("received_from")
            if not sender:
                continue
            if sender not in self.graph:
                self.graph.add_node(sender)
                
            # Communication interaction: increment edge with self.node_id
            if sender != self.node_id:
                if self.graph.has_edge(sender, self.node_id):
                    self.graph[sender][self.node_id]['weight'] = self.graph[sender][self.node_id].get('weight', 1.0) + 1.0
                else:
                    self.graph.add_edge(sender, self.node_id, weight=1.0)
                    
            url = r.get("url")
            if url:
                reports_by_url.setdefault(url, []).append(r)
                
        # Consensus validation interactions (agreement matches)
        for url, url_reports in reports_by_url.items():
            for i in range(len(url_reports)):
                for j in range(i + 1, len(url_reports)):
                    node_i = url_reports[i].get("node_address") or url_reports[i].get("node_id")
                    node_j = url_reports[j].get("node_address") or url_reports[j].get("node_id")
                    
                    if node_i and node_j and node_i != node_j:
                        vote_i = url_reports[i].get("is_reachable")
                        vote_j = url_reports[j].get("is_reachable")
                        
                        # Weight represents validation agreement
                        weight_modifier = 1.5 if vote_i == vote_j else 0.1
                        
                        # Scale based on current reputations
                        rep_i = self.ewma_reputations.get(node_i, 0.90)
                        rep_j = self.ewma_reputations.get(node_j, 0.90)
                        combined_trust = (rep_i + rep_j) / 2.0
                        scaled_weight = weight_modifier * combined_trust
                        
                        # Update edge node_i -> node_j
                        if self.graph.has_edge(node_i, node_j):
                            self.graph[node_i][node_j]['weight'] = self.graph[node_i][node_j].get('weight', 1.0) + scaled_weight
                        else:
                            self.graph.add_edge(node_i, node_j, weight=scaled_weight)
                            
                        # Update edge node_j -> node_i
                        if self.graph.has_edge(node_j, node_i):
                            self.graph[node_j][node_i]['weight'] = self.graph[node_j][node_i].get('weight', 1.0) + scaled_weight
                        else:
                            self.graph.add_edge(node_j, node_i, weight=scaled_weight)

    def _calculate_graph_trust_scores(self) -> Dict[str, float]:
        """
        Calculate normalized graph trust scores for all nodes in the interaction graph.
        Uses the exact pagerank and degree anomaly logic from 2ndUDScalability_Malicious.ipynb:
          pagerank_z = |(pagerank - mean) / (std + 1e-9)|
          deg = in_degree + out_degree
          deg_z = |(deg - mean) / (std + 1e-9)|
          graph_score_raw = (pagerank_z + deg_z) / 2.0
          graph_score = (graph_score_raw - min) / (max - min + 1e-9)
        Since the notebook's graph_score represents maliciousness/anomaly, we invert it
        as (1.0 - graph_score) to get the GraphTrustScore (higher is more trusted).
        """
        scores = {}
        if not self.graph or len(self.graph.nodes) == 0:
            return {}
            
        nodes_list = list(self.graph.nodes)
        if len(nodes_list) <= 1:
            return {n: 0.95 for n in nodes_list}
            
        # 1. Pagerank Centrality
        try:
            pagerank = nx.pagerank(self.graph, weight='weight')
        except Exception as e:
            logger.warning(f"Error calculating pagerank: {e}")
            pagerank = {n: 1.0 / len(nodes_list) for n in nodes_list}
            
        # 2. Degree
        in_deg = dict(self.graph.in_degree(weight="weight"))
        out_deg = dict(self.graph.out_degree(weight="weight"))
        
        pr_vals = np.array([pagerank.get(node, 0.0) for node in nodes_list])
        deg_vals = np.array([in_deg.get(node, 0.0) + out_deg.get(node, 0.0) for node in nodes_list])
        
        # Calculate means and std devs
        pr_mean = np.mean(pr_vals)
        pr_std = np.std(pr_vals)
        deg_mean = np.mean(deg_vals)
        deg_std = np.std(deg_vals)
        
        # Calculate one-sided Z-scores (only penalizing below mean)
        pr_z = np.clip((pr_mean - pr_vals) / (pr_std + 1e-9), 0.0, None)
        deg_z = np.clip((deg_mean - deg_vals) / (deg_std + 1e-9), 0.0, None)
        
        graph_score_raw = (pr_z + deg_z) / 2.0
        
        raw_min = graph_score_raw.min()
        raw_max = graph_score_raw.max()
        
        # Scale to 0-1 range
        if raw_max - raw_min > 1e-9:
            graph_score = (graph_score_raw - raw_min) / (raw_max - raw_min + 1e-9)
        else:
            graph_score = np.zeros_like(graph_score_raw)
            
        # Invert to trust score
        graph_trust_scores = 1.0 - graph_score
        
        logger.info(f"Graph Trust calculation details:")
        for idx, node in enumerate(nodes_list):
            logger.info(f"  Node {node}: PR={pr_vals[idx]:.4f} (z_anom={pr_z[idx]:.4f}), Deg={deg_vals[idx]:.4f} (z_anom={deg_z[idx]:.4f}) -> RawAnom={graph_score_raw[idx]:.4f} -> NormAnom={graph_score[idx]:.4f} -> Trust={graph_trust_scores[idx]:.4f}")
        
        
        for idx, node in enumerate(nodes_list):
            scores[node] = float(np.clip(graph_trust_scores[idx], 0.0, 1.0))
            
        return scores

    def compute_graph_anomaly_scores(
        self, node_ids: List[str], reports: List[Dict]
    ) -> Dict[str, float]:
        """
        Compute per-epoch peer-deviation anomaly scores using the networkx interaction
        graph that was already built by _update_interaction_graph().

        Algorithm (matches ensemble_detector._calculate_graph_anomaly_scores):
          1. For each node obtain PageRank and weighted total-degree from self.graph.
          2. Compute absolute z-scores for both metrics across the node population.
          3. Average the two z-scores, then min-max normalise to [0, 1].
          4. Nodes absent from the graph receive a neutral score of 0.5.

        Higher score  = more anomalous / more likely malicious.
        Lower  score  = behaviour consistent with the peer group.

        The result is stored in self.graph_anomaly_scores and returned.
        """
        # Default for nodes not in the interaction graph yet
        DEFAULT_SCORE = 0.5

        if not self.graph or len(self.graph.nodes) == 0:
            self.graph_anomaly_scores = {nid: DEFAULT_SCORE for nid in node_ids}
            return self.graph_anomaly_scores

        graph_nodes = list(self.graph.nodes)

        # ── 1. Graph metrics ─────────────────────────────────────────────────
        try:
            pagerank = nx.pagerank(self.graph, weight="weight")
        except Exception as e:
            logger.warning(f"PageRank failed in compute_graph_anomaly_scores: {e}")
            pagerank = {n: 1.0 / max(len(graph_nodes), 1) for n in graph_nodes}

        in_deg  = dict(self.graph.in_degree(weight="weight"))
        out_deg = dict(self.graph.out_degree(weight="weight"))

        pr_vals  = np.array([pagerank.get(n, 0.0)                       for n in graph_nodes])
        deg_vals = np.array([in_deg.get(n, 0.0) + out_deg.get(n, 0.0)  for n in graph_nodes])

        # ── 2. Two-sided absolute z-scores (same as ensemble_detector) ───────
        pr_z  = np.abs((pr_vals  - pr_vals.mean())  / (pr_vals.std()  + 1e-9))
        deg_z = np.abs((deg_vals - deg_vals.mean()) / (deg_vals.std() + 1e-9))

        # ── 3. Average and min-max normalise to [0, 1] ───────────────────────
        raw_score = (pr_z + deg_z) / 2.0
        s_min, s_max = raw_score.min(), raw_score.max()
        if s_max - s_min > 1e-9:
            norm_score = (raw_score - s_min) / (s_max - s_min + 1e-9)
        else:
            # All nodes behave identically — no anomaly signal
            norm_score = np.full_like(raw_score, 0.0)

        graph_score_map = {n: float(norm_score[i]) for i, n in enumerate(graph_nodes)}

        logger.info(
            "Graph anomaly scores computed for %d graph nodes. "
            "Range [%.4f, %.4f]",
            len(graph_nodes), float(norm_score.min()), float(norm_score.max()),
        )
        for n, s in graph_score_map.items():
            logger.debug("  graph_anomaly  node=%s  score=%.4f", n, s)

        # ── 4. Map back to the requested node_ids with fallback ───────────────
        self.graph_anomaly_scores = {
            nid: graph_score_map.get(nid, DEFAULT_SCORE) for nid in node_ids
        }
        # Also include any extra graph-node scores for the single-node path
        for n, s in graph_score_map.items():
            if n not in self.graph_anomaly_scores:
                self.graph_anomaly_scores[n] = s

        return self.graph_anomaly_scores

    def load_monitoring_history(self) -> None:
        """Load website monitoring history from JSON file"""
        self.history_file = os.path.join(os.path.dirname(__file__), '..', f'runtime_history_{self.node_id}.json')
        self.monitoring_history = {
            "latencies": deque(maxlen=50),
            "successes": deque(maxlen=50)
        }
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r') as f:
                    data = json.load(f)
                latencies = data.get("latencies", [])
                successes = data.get("successes", [])
                self.monitoring_history["latencies"] = deque(latencies, maxlen=50)
                self.monitoring_history["successes"] = deque(successes, maxlen=50)
                logger.info(f"📂 Loaded global monitoring history with {len(latencies)} samples")
            except Exception as e:
                logger.error(f"Failed to load monitoring history: {e}")

    def save_monitoring_history(self) -> None:
        """Save website monitoring history to JSON file"""
        try:
            data = {
                "latencies": list(self.monitoring_history["latencies"]),
                "successes": list(self.monitoring_history["successes"])
            }
            with open(self.history_file, 'w') as f:
                json.dump(data, f, indent=4)
            logger.debug(f"💾 Saved monitoring history to {self.history_file}")
        except Exception as e:
            logger.error(f"Failed to save monitoring history: {e}")

    def process_monitoring_result(self, result: Dict) -> Dict:
        """
        Process a single runtime website monitoring result.
        Maintains sliding window of 50 samples, extracts features if >= 20 samples,
        runs ML inference, and updates reputation state.
        """
        try:
            website = result.get('url', 'unknown')

            # 1. Extract measurements
            # Monitor results carry http_status/status; serialized reports carry
            # status_code/is_reachable. Accept both so failure detection is real.
            response_time_ms = float(result.get('response_ms', result.get('response_time_ms', -1)))
            _raw_status = result.get('status_code')
            if _raw_status is None:
                _raw_status = result.get('http_status')
            try:
                status_code = int(_raw_status) if _raw_status is not None else 0
            except (TypeError, ValueError):
                status_code = 0
            is_reachable = result.get('is_reachable')
            if is_reachable is None:
                is_reachable = result.get('status') != 'error'

            # If response_ms is invalid/negative, treat it as failure / very high latency
            if response_time_ms < 0:
                response_time_ms = 0.0

            success = 1 if (status_code > 0 and status_code < 400 and is_reachable) else 0

            # 2. Append to history deques
            self.monitoring_history["latencies"].append(response_time_ms)
            self.monitoring_history["successes"].append(success)

            # Persist history
            self.save_monitoring_history()

            latencies_len = len(self.monitoring_history["latencies"])

            # 3. Check minimum sample requirement
            MIN_SAMPLES = 20
            if latencies_len < MIN_SAMPLES:
                # Skip ML inference, assign temporary reputation = 1.0
                logger.info(f"Skipping ML for {website}: collected {latencies_len}/{MIN_SAMPLES} samples")
                
                # Update reputation module with temporary reputation
                self.reputation[self.node_id] = 1.0
                self.ewma_reputations[self.node_id] = 1.0
                self.anomaly_probabilities[self.node_id] = 0.0
                if self.node_id not in self.reputation_history:
                    self.reputation_history[self.node_id] = []
                self.reputation_history[self.node_id].append(1.0)
                self.mitigation_actions[self.node_id] = self.apply_mitigation_policy(1.0, self.node_id)
                
                return {
                    **result,
                    'ml_processed': False,
                    'ml_prediction': 'unknown',
                    'ml_score': 1.0
                }

            # 4. Feature Extraction (MILLISECONDS - matches trained artifacts)
            import scipy.stats
            
            latencies_list = list(self.monitoring_history["latencies"])
            successes_list = list(self.monitoring_history["successes"])
            
            rtts = np.array(latencies_list)
            
            avg_latency = float(np.mean(rtts))
            latency_var = float(np.var(rtts))
            std_latency = float(np.std(rtts))
            
            # Handle skewness and kurtosis exceptions when std is 0
            if np.std(rtts) == 0:
                skewness = 0.0
                kurtosis = 0.0
            else:
                skewness = float(scipy.stats.skew(rtts))
                kurtosis = float(scipy.stats.kurtosis(rtts))
                
            p95_latency = float(np.percentile(rtts, 95))
            max_latency = float(np.max(rtts))
            failure_rate = float(1.0 - np.mean(successes_list))

            # Feature dictionary with exact training names and order
            features = {
                'avg_latency': avg_latency,
                'latency_var': latency_var,
                'std_latency': std_latency,
                'skewness': skewness,
                'kurtosis': kurtosis,
                'p95_latency': p95_latency,
                'max_latency': max_latency,
                'failure_rate': failure_rate
            }

            # 5. Run Hybrid ML Inference
            smoothed_reputation, decision = self.evaluate_node(self.node_id, features)
            
            # malicious_probability is 1.0 - smoothed_reputation
            malicious_probability = float(1.0 - smoothed_reputation)
            
            ml_prediction = 'malicious' if decision.action in ['SLASHED', 'QUARANTINE'] else 'honest'

            logger.info(f"ML Inference complete for {website}: rep={smoothed_reputation:.4f}, mal_prob={malicious_probability:.4f}, action={decision.action}")

            return {
                **result,
                'ml_processed': True,
                'ml_prediction': ml_prediction,
                'ml_score': smoothed_reputation
            }

        except Exception as e:
            logger.error(f"Error processing monitoring result: {e}")
            return {
                **result,
                'ml_processed': False,
                'ml_prediction': 'error',
                'ml_score': 0.5
            }


class MLConsensusEngine(EnhancedMLConsensusEngine):
    """Compatibility wrapper for legacy imports."""

    def load_ensemble_models(self) -> None:
        """Legacy alias to load enhanced models."""
        self.load_enhanced_models()

    def predict_malicious_probability(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Legacy wrapper for prediction.

        Takes a DataFrame where each row is a feature set, computes the enhanced
        reputation (probability of *honest*) via `calculate_enhanced_reputation`,
        then returns a DataFrame with a single column `p_malicious` representing
        the probability of being malicious (i.e. 1 - reputation).
        """
        if features_df.empty:
            return pd.DataFrame(columns=["p_malicious"])
        # Compute reputation for each row
        reputations = [
            self.calculate_enhanced_reputation(row.to_dict())
            for _, row in features_df.iterrows()
        ]
        # Convert to malicious probability
        malicious = [1.0 - r for r in reputations]
        return pd.DataFrame({"p_malicious": malicious})

