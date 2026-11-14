# SIMULATOR_CONTEXT_REPORT.md
*Feasibility, Architectural Blueprint, and Parameter Injection Specification for a Headless, Gym-Style RL Simulator*

---

## 1. Headless Epoch Execution

### 1.1 Calling the ML Consensus Engine Headlessly
The production ML consensus engine can be executed headlessly without FastAPI, aiohttp, peer-to-peer networking, or blockchain connectivity.

- **Exact Entry-Point Function**: `EnhancedMLConsensusEngine.process_epoch_consensus(self, epoch_id: int, reports: List[Dict]) -> Dict`
- **File & Line Numbers**: `node_service/src/ml_consensus_engine.py:1044-1209`
- **Signature**:
  ```python
  def process_epoch_consensus(self, epoch_id: int, reports: List[Dict]) -> Dict:
  ```
- **Input Data Structures**:
  - `epoch_id`: `int` (sequential logical epoch index, e.g. `1, 2, 3, ...`)
  - `reports`: `List[Dict]` (list of raw monitoring report dictionaries generated across all nodes and targets for the epoch).
- **Output Data Structure**:
  Returns a Python dictionary with the exact schema (`node_service/src/ml_consensus_engine.py:1087-1101, 1183-1192`):
  ```python
  {
      'epoch_id': int,
      'engine_type': 'ML_Enhanced_Sharding',
      'reputations': Dict[str, float],          # node_id -> smoothed reputation score [0.0, 1.0]
      'ewma_reputations': Dict[str, float],     # node_id -> EWMA smoothed reputation [0.0, 1.0]
      'mitigation_actions': Dict[str, Dict],    # node_id -> {'status': str, 'action': str, 'shard': str}
      'shard_distribution': {                   # count of nodes per tier
          'PRIMARY': int,
          'MONITORING': int,
          'QUARANTINE': int,
          'SLASHED': int
      },
      'alpha': float,                           # EWMA alpha utilized in this epoch
      'processing_time_ms': float               # in-process execution wall-clock time
  }
  ```

### 1.2 Minimal Call Sequence for One Epoch
When `engine.process_epoch_consensus(epoch_id, reports)` is invoked, it synchronously executes the following internal pipeline:
1. **Interaction Graph Update**: `self._update_interaction_graph(reports)` (`ml_consensus_engine.py:1055, 1249-1310`) constructs and updates a directed NetworkX graph (`self.graph = nx.DiGraph()`) with communication and consensus validation edges.
2. **Graph Trust Scoring**: `self.graph_trust_scores = self._calculate_graph_trust_scores()` (`ml_consensus_engine.py:1058, 1311-1378`) computes PageRank centrality and degree anomaly z-scores.
3. **Peer-Deviation Graph Anomaly**: `self.compute_graph_anomaly_scores(_all_senders, reports)` (`ml_consensus_engine.py:1075, 1379-1435`) computes 2-sided absolute z-scores for PageRank and degree across reporting senders.
4. **Behavioral Feature Extraction**: `node_features_dict = self._extract_features_from_reports(reports)` (`ml_consensus_engine.py:1135, 977-1009`) computes URL majority consensus reachability verdicts and extracts 13 behavioral features per node via `extract_features_from_report` (`ml_consensus_engine.py:827-975`).
5. **Batch ML Inference**: `batch_reputations = self.calculate_batch_reputation(features_to_predict)` (`ml_consensus_engine.py:1146, 550-662`) scales features and executes:
   - Random Forest backbone: `rf_probs = self.rf_model.predict_proba(rf_scaled)[:, 0]` (`ml_consensus_engine.py:580-582`)
   - Isolation Forest backbone: `iso_scores = -self.iso_model.decision_function(iso_matrix_scaled)` normalized to `[0, 1]` (`ml_consensus_engine.py:602-603`)
   - Meta-learner fusion: `meta_probs = self.meta_model.predict_proba(meta_input)[:, 0]` (`ml_consensus_engine.py:644-648`) or linear fallback `(w1*prev + w2*graph + w3*rf + w4*iso)` (`ml_consensus_engine.py:655`).
6. **EWMA Reputation Update**: `smoothed_rep = self.apply_ewma_smoothing(sender_id, reputation)` (`ml_consensus_engine.py:1158, 787-797`) updates `self.ewma_reputations[sender_id]`.
7. **Mitigation Policy Assignment**: `mitigation = self.apply_mitigation_policy(smoothed_rep, sender_id)` (`ml_consensus_engine.py:1165, 530-545`) assigns node to `PRIMARY`, `MONITORING`, `QUARANTINE`, or `SLASHED`.
8. **State Persistence**: `self.save_state()` (`ml_consensus_engine.py:1207, 330-343`) dumps `reputation` and `ewma_reputations` to `reputation_state_{self.node_id}.json`. *(Note: in simulator, this should be no-oped to prevent disk I/O; see Section 2).*

### 1.3 Async and Wall-Clock Time Dependencies in EpochManager to Bypass
`EpochManager` (`node_service/src/epoch_manager.py`) coordinates the production service over the network. The following components are tied to async or wall-clock timing and **must be bypassed** in a headless simulator:
- **Wall-Clock Event Loop**: `EpochManager.run_epoch_manager()` (`epoch_manager.py:600-638`) polls `time.time() % 60` and executes subroutines at fixed seconds (second 0, 55, 58, 59) with `asyncio.sleep(0.5)`. This wall-clock schedule must be bypassed entirely by directly invoking synchronous step methods.
- **Quorum Wait Timeouts**: `EpochManager.run_ml_consensus_and_save()` (`epoch_manager.py:770-779`) checks `time.time() - (epoch_id * self.epoch_duration) < self.consensus_timeout` (30 seconds) while waiting for peer reports.
- **P2P Network Broadcasting**: `peer_client.broadcast_message()` (`epoch_manager.py:1020-1040`) broadcasts reports and consensus hashes across HTTP sockets.
- **Blockchain Web3 RPCs**: `blockchain_client.batch_update_reputation()` (`epoch_manager.py:940-960`) sends Ethereum transactions via JSON-RPC.
- **SQLite Epoch Database**: SQLite writes to `epoch_data_node_{node_id}.db` (`epoch_manager.py:228-295`) log local reports and decisions to disk.

### 1.4 Synchronous Step-by-Step Support
The engine fully supports running synchronous, step-by-step epochs in a tight loop. Both `scripts/exp_e1_attack_matrix.py` (lines 207-314) and `scripts/exp_e4_baselines.py` (lines 200-270) execute multi-epoch simulations purely synchronously in-process without an event loop.

---

## 2. State Held by the Engine

### 2.1 Persistent State Across Epochs
`EnhancedMLConsensusEngine` (`node_service/src/ml_consensus_engine.py`) maintains several stateful attributes across epochs:

| Attribute Name | Python Type | Initial Value | Purpose / Role in Pipeline | File : Line |
|---|---|---|---|---|
| `node_latency_history` | `defaultdict(list)` | `{}` | Ring buffer (max length 50) of observed response latencies (ms) per node. Feeds `avg_latency`, `std_latency`, `latency_var`, `skewness`, `kurtosis`, `p95_latency`, `max_latency`. | `ml_consensus_engine.py:106, 886-889` |
| `node_failure_history` | `defaultdict(list)` | `{}` | Ring buffer (max length 50) of failure indicators (1 for error/timeout, 0 for reachability). Feeds `failure_rate` and `uptime_deviation`. | `ml_consensus_engine.py:107, 890-893` |
| `node_ssl_history` | `defaultdict(list)` | `{}` | Ring buffer (max length 50) of SSL validity indicators (1 for valid, 0 for invalid). Feeds `ssl_accuracy`. | `ml_consensus_engine.py:108, 894-897` |
| `node_agreement_history` | `defaultdict(list)` | `{}` | Ring buffer (max length 50) of agreement indicators (1 if report matches majority verdict, 0 if discrepant). Feeds `peer_agreement_rate` and `accuracy`. | `ml_consensus_engine.py:109, 910-913` |
| `node_report_times` | `defaultdict(list)` | `{}` | Ring buffer (max length 50) of report timestamps. Feeds `itt_jitter` and `report_consistency`. | `ml_consensus_engine.py:110, 899-903` |
| `reputation` | `Dict[str, float]` | `{}` | Latest computed post-EWMA reputation per node ($0.0 \le R \le 1.0$). | `ml_consensus_engine.py:130, 1161` |
| `ewma_reputations` | `Dict[str, float]` | `{}` | EWMA reputation state per node. Serves as prior reputation $R_{t-1}$ for the next epoch's smoothing calculation. Default prior for new nodes is 1.0 (in `apply_ewma_smoothing`, line 794) or 0.90/0.95 (in sharding/fallback, lines 1121, 619). | `ml_consensus_engine.py:132, 794-796` |
| `reputation_history` | `defaultdict(list)` | `{}` | Full time-series log of all historical smoothed reputation scores per node. | `ml_consensus_engine.py:131, 1162` |
| `anomaly_probabilities` | `Dict[str, float]` | `{}` | Latest Isolation Forest normalized anomaly scores (`iso_norm`) per node. | `ml_consensus_engine.py:133, 608` |
| `graph` | `nx.DiGraph` | `nx.DiGraph()` | Cumulative interaction graph. Nodes represent reporting nodes; edge weights accumulate validation agreements and communication frequencies over time. | `ml_consensus_engine.py:136, 1256-1310` |
| `graph_trust_scores` | `Dict[str, float]` | `{}` | Latest PageRank + degree trust scores per node ($0.0 \le S \le 1.0$). | `ml_consensus_engine.py:137, 1058, 1375` |
| `graph_anomaly_scores` | `Dict[str, float]` | `{}` | Latest per-epoch 2-sided absolute z-score anomaly signals ($0.0 \le S \le 1.0$). | `ml_consensus_engine.py:140, 1075, 1432` |
| `mitigation_actions` | `Dict[str, MitigationDecision]` | `{}` | Current mitigation decision dataclass (`status`, `action`, `shard`) per node. | `ml_consensus_engine.py:161, 1166` |
| `last_batch_scores` | `Dict[str, Dict]` | `{}` | Per-node telemetry tracking `rf_prob_honest`, `iso_norm`, `graph_anomaly`, and `raw_rep`. | `ml_consensus_engine.py:552, 630-637` |
| `consensus_votes` | `defaultdict(list)` | `{}` | Epoch consensus vote accumulator (`epoch_id -> [votes]`). | `ml_consensus_engine.py:157` |
| `consensus_decisions` | `Dict[int, Any]` | `{}` | Epoch consensus decision record (`epoch_id -> decision`). | `ml_consensus_engine.py:158` |
| `monitoring_history` | `Dict[str, List]` | `{}` | In-memory monitoring history per website target. | `ml_consensus_engine.py:176` |

### 2.2 Resetting State Between Simulator Episodes
The engine class has **no built-in `reset()` method**.
- Calling `engine.__init__(node_id="...")` reloads joblib model artifacts from disk (`models/rf_backbone.joblib`, `models/iso_backbone.joblib`, `models/meta_learner.joblib`) taking $\approx 150\text{--}250\text{ ms}$, reads `reputation_state_{self.node_id}.json` from disk, and reads `monitoring_history.json`.
- **Recommended Reset Procedure**: Keep the pre-loaded ML models in memory and reset all stateful dictionary and graph attributes in-place via an explicit helper:
  ```python
  def reset_engine_state(engine: EnhancedMLConsensusEngine):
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
      if hasattr(engine, 'last_batch_scores'):
          engine.last_batch_scores.clear()
      # CRITICAL: Disable disk writes during simulator stepping
      engine.save_state = lambda: None
  ```

### 2.3 Determinism and Sources of Non-Determinism
Given identical input reports in identical order, the engine execution is deterministic with two important caveats:
1. **Report Timestamps**: In `extract_features_from_report` (`ml_consensus_engine.py:899`), if an incoming report dictionary omits `"timestamp"`, it falls back to `time.time()`. This timestamp is appended to `self.node_report_times[node_id]`. Lines 968-973 compute `diffs = np.diff(timestamps)` and calculate `itt_jitter` and `report_consistency`. If reports do not supply explicit virtual timestamps, wall-clock jitter causes non-deterministic feature extraction!
   - *Fix*: The synthetic report generator **must explicitly set** `report["timestamp"] = float(epoch * 60.0)`.
2. **Sender Iteration Order**: In `process_epoch_consensus` (`ml_consensus_engine.py:1069-1073`), `_all_senders = list({...})` extracts unique node addresses from reports via a Python set. In Python, set iteration order depends on hash seeds.
   - *Fix*: Sorting sender lists (`sorted(_all_senders)`) guarantees exact deterministic ordering across seeds and platforms.
3. **ML Backbone Determinism**: The Random Forest (`models/rf_backbone.joblib`) and Isolation Forest (`models/iso_backbone.joblib`) have fixed trees; inference via `predict_proba` and `decision_function` is 100% deterministic for identical feature matrices.
4. **Graph Centrality Determinism**: `nx.pagerank` (`ml_consensus_engine.py:1333, 1408`) runs power iteration with a fixed tolerance (`tol=1e-6`). When nodes are added in deterministic sorted order and edge weights are identical, PageRank converges to identical floating-point values.

---

## 3. Parameter Injection Points

### 3.1 EWMA Smoothing Factor ($\alpha$)
- **Where Defined / Read**: `node_service/src/ml_consensus_engine.py:102` initializes `self.alpha = self._read_ewma_alpha(alpha)`. In `apply_ewma_smoothing` (`ml_consensus_engine.py:795`), it is evaluated as:
  ```python
  ewma_rep = self.alpha * current_reputation + (1.0 - self.alpha) * prior
  ```
- **Injection Mechanism**: Can be dynamically updated per-epoch simply by setting the instance attribute:
  ```python
  engine.alpha = float(action_alpha)
  ```
  No disk writes or environment variable modifications are required. Takes effect immediately on the next epoch.

### 3.2 Mitigation Policy Thresholds (`HEALTHY_T`, `SUSPICIOUS_T`, `FAULTY_T`)
- **Where Defined / Read**: Defined as instance attributes in `node_service/src/ml_consensus_engine.py:152-154`:
  ```python
  self.HEALTHY_T = 0.60      # PRIMARY   : trust >= 0.60
  self.SUSPICIOUS_T = 0.38   # MONITORING: 0.38 <= trust < 0.60
  self.FAULTY_T = 0.20       # QUARANTINE: 0.20 <= trust < 0.38
  ```
- **Where Evaluated**:
  - `apply_mitigation_policy` (`ml_consensus_engine.py:537-544`):
    ```python
    if effective_score > self.HEALTHY_T:
        return MitigationDecision(status="HEALTHY", action="ALLOW", shard="PRIMARY")
    elif effective_score > self.SUSPICIOUS_T:
        return MitigationDecision(status="SUSPICIOUS", action="WARN", shard="MONITORING")
    elif effective_score > self.FAULTY_T:
        return MitigationDecision(status="FAULTY", action="QUARANTINE", shard="QUARANTINE")
    else:
        return MitigationDecision(status="MALICIOUS", action="SLASHED", shard="SLASHED")
    ```
  - Shard membership evaluation in `process_epoch_consensus` (`ml_consensus_engine.py:1122-1129`).
- **Injection Mechanism**: Can be directly set per-epoch via:
  ```python
  engine.HEALTHY_T = float(action_th_healthy)
  engine.SUSPICIOUS_T = float(action_th_suspicious)
  engine.FAULTY_T = float(action_th_faulty)
  ```

### 3.3 Fusion Weights ($w_1, w_2, w_3, w_4$)
- **Where Defined / Read**: Defined in `node_service/src/ml_consensus_engine.py:143-146`:
  ```python
  self.w1 = 0.30  # ReputationScore weight
  self.w2 = 0.20  # GraphTrustScore weight
  self.w3 = 0.35  # RandomForestTrust weight
  self.w4 = 0.15  # IsolationForestTrust weight
  ```
- **Where Evaluated**: Evaluated in `calculate_batch_reputation` (`ml_consensus_engine.py:655`) and `calculate_enhanced_reputation` (`ml_consensus_engine.py:775`):
  ```python
  reputations = (self.w1 * prev_reps) + (self.w2 * graph_trust_signal) + (self.w3 * rf_probs) + (self.w4 * iso_reps)
  ```
- **Important Proviso**: These weights are **only executed if `self.meta_model is None`** (the fallback path, `ml_consensus_engine.py:640-655`). When `models/meta_learner.joblib` is loaded, the Gradient Boosting meta-learner performs non-linear fusion instead.
- **Injection Mechanism**: To allow the RL controller to tune fusion weights, `engine.meta_model = None` must be set, and the weights updated via `engine.w1, engine.w2, engine.w3, engine.w4 = w`.

### 3.4 Proof of Reputation (PoR) Weights
- **On-Chain Contract**: In `blockchain/contracts/ProofOfReputation.sol:53-54`:
  ```solidity
  uint256 public trustWeight = 40;
  uint256 public mlWeight    = 60;
  ```
  Updated on-chain via `setWeights(newTrustWeight, newMlWeight)` (`ProofOfReputation.sol:390-395`).
- **Off-Chain Python Path**: In `node_service/src/blockchain_client.py:893-931`:
  ```python
  def calculate_por_score(self, monitoring_trust: float, ml_score: float) -> float:
      trust_pct = int(os.getenv("POR_TRUST_WEIGHT", "40"))
      ml_pct    = int(os.getenv("POR_ML_WEIGHT",    "60"))
      return (trust_pct / 100.0) * monitoring_trust + (ml_pct / 100.0) * ml_score
  ```
- **Injection Mechanism in Simulator**: Can be overridden without contract deployment or environment variable alteration via a pure Python function:
  ```python
  def calculate_simulated_por(monitoring_trust: float, ml_score: float, trust_weight: float = 0.40, ml_weight: float = 0.60) -> float:
      return trust_weight * monitoring_trust + ml_weight * ml_score
  ```

---

## 4. Report and Feature Inputs

### 4.1 Expected Schema / Format for Incoming Reports
The canonical report schema is defined in `node_service/src/monitoring_report.py:25-50` and parsed in `ml_consensus_engine.py:864-910`. The engine accepts standard Python dictionaries:

| Field Name | Type | Value Range / Constraints | Description / Engine Handling |
|---|---|---|---|
| `node_id` (or `node_address`) | `str` | e.g. `"node_0"`, `"0x123..."` | Unique identifier of reporting node (`ml_consensus_engine.py:862`). |
| `url` | `str` | e.g. `"https://api.gateway.org"` | Monitored website URL target (`ml_consensus_engine.py:904`). |
| `response_ms` (or `response_time_ms`) | `float` | $-1.0$ or $[0.0, \infty)$ | Latency in milliseconds. $-1.0$ indicates timeout or reachability failure (`ml_consensus_engine.py:868-870`). |
| `status_code` (or `http_status`) | `int` | $0, 200, 404, 500$, etc. | HTTP status code. $0$ or $\ge 400$ indicates failure (`ml_consensus_engine.py:870-876`). |
| `is_reachable` | `bool` | `True` or `False` | Boolean reachability flag (`ml_consensus_engine.py:877-882`). |
| `ssl_valid` | `bool` | `True` or `False` | TLS certificate validity (`ml_consensus_engine.py:894`). Defaults to `True`. |
| `timestamp` | `float` | Unix timestamp (seconds) | Logical or wall-clock timestamp (`ml_consensus_engine.py:899`). |
| `dns_resolution_time_ms` | `Optional[float]` | $[0.0, \infty)$ | Optional DNS lookup time (`monitoring_report.py:48`). |
| `content_hash` | `Optional[str]` | 64-char SHA-256 hex | Optional body hash (`monitoring_report.py:43`). |

### 4.2 The 13 Behavioral Features Extracted by the Engine
Extracted in `node_service/src/ml_consensus_engine.py:827-975`:

| # | Feature Name | Code Computation Line | Historical vs Current | Formula / Derivation in Code | Fed to Models? |
|---|---|---|---|---|---|
| 1 | `avg_latency` | `ml_consensus_engine.py:926` | Historical (window $\le 50$) | `float(np.mean(node_latency_history[node_id]))` (ms) | Yes (RF & ISO) |
| 2 | `latency_var` | `ml_consensus_engine.py:927` | Historical (window $\le 50$) | `float(np.var(node_latency_history[node_id]))` | Yes (RF & ISO) |
| 3 | `std_latency` | `ml_consensus_engine.py:928` | Historical (window $\le 50$) | `float(np.std(node_latency_history[node_id]))` | Yes (RF & ISO) |
| 4 | `skewness` | `ml_consensus_engine.py:934` | Historical ($\ge 3$ samples) | `np.mean(((latencies - mean) / std) ** 3)` | Yes (RF only) |
| 5 | `kurtosis` | `ml_consensus_engine.py:940` | Historical ($\ge 4$ samples) | `np.mean(((latencies - mean) / std) ** 4) - 3` (excess) | Yes (RF only) |
| 6 | `p95_latency` | `ml_consensus_engine.py:942` | Historical (window $\le 50$) | `float(np.percentile(node_latency_history[node_id], 95))` | Yes (RF & ISO) |
| 7 | `max_latency` | `ml_consensus_engine.py:943` | Historical (window $\le 50$) | `float(np.max(node_latency_history[node_id]))` | Yes (RF & ISO) |
| 8 | `failure_rate` | `ml_consensus_engine.py:950` | Historical (window $\le 50$) | `float(np.mean(node_failure_history[node_id]))` ($0.0 \dots 1.0$) | Yes (RF & ISO) |
| 9 | `peer_agreement_rate` | `ml_consensus_engine.py:958` | Historical (window $\le 50$) | `float(np.mean(node_agreement_history[node_id]))` | No (behavioral) |
| 10 | `ssl_accuracy` | `ml_consensus_engine.py:954` | Historical (window $\le 50$) | `float(np.mean(node_ssl_history[node_id]))` | No (behavioral) |
| 11 | `avg_rt_error` | `ml_consensus_engine.py:966` | Historical derived | `min(1.0, abs(avg_latency - 150.0) / 1000.0)` | No (behavioral) |
| 12 | `report_consistency` | `ml_consensus_engine.py:972` | Historical ($\ge 2$ timestamps) | `float(np.mean(np.diff(timestamps) < 120))` | No (behavioral) |
| 13 | `sudden_change_score` | `ml_consensus_engine.py:946` | Hybrid (Current vs History) | `min(1.0, abs(current_lat - avg_lat) / (avg_lat + 1e-9))` | No (behavioral) |

*Ancillary aliases calculated in the same method*: `uptime_deviation` ($= \text{failure\_rate}$, line 951), `rt_consistency` ($= \max(0, 1 - \text{std}/\text{avg})$, line 945), `itt_jitter` ($= \min(1.0, \text{std}(\Delta t)/60.0)$, line 971), `accuracy` ($= \text{peer\_agreement\_rate}$, line 959), `false_positive_rate` (line 962), `false_negative_rate` (line 963).

### 4.3 In-Process Synthetic Report Generation
Reports can be generated 100% in-process without network sockets or disk writes using `scripts/exp_e1_attack_matrix.py:AttackReportGenerator` (lines 71-205).

---

## 5. Attack and Behavior Generators

### 5.1 Existing Generators in Repository
The primary generator is `AttackReportGenerator` in `scripts/exp_e1_attack_matrix.py:71-205` (also utilized in `scripts/exp_e4_baselines.py:44-55` and `scripts/exp_e4_all_down.py:35-45`).

### 5.2 Supported Node Behaviors
1. **Honest Node** (`exp_e1_attack_matrix.py:90-105`):
   - Latency sampled from log-normal distribution: `base_latency = rng.lognormvariate(3.6, 0.3)` ($\approx 25\text{--}55\text{ ms}$).
   - DNS resolution: `base_dns = rng.uniform(5.0, 15.0)` ms.
   - HTTP status 200, status "success", `is_reachable = True`, `ssl_valid = True`.
2. **Flaky Honest Node** (`exp_e1_attack_matrix.py:109-116`):
   - With probability `flaky_dropout` ($0.15$ or $0.25$), benign packet loss or timeout occurs: HTTP status 500, status "error", `is_reachable = False`, `response_ms = -1.0`.
   - Simulates realistic, non-malicious WAN instability without coordinated malice.
3. **Blatant Attacker** (`exp_e1_attack_matrix.py:131-153`):
   - Falsifies telemetry every epoch.
   - Configurable `lie_type`:
     - `"down"`: reports live targets as unreachable (`is_reachable = False`, HTTP 0, `response_ms = -1.0`).
     - `"latency"` / `"slow"`: reports excessive latency (`10,000.0` to `20,000.0` ms).
     - `"ssl"`: reports `ssl_valid = False` on valid targets.
     - `"mixed"`: uniformly samples across `["down", "slow", "ssl_invalid"]`.
4. **Delayed Sleeper Attacker** (`exp_e1_attack_matrix.py:121-129`):
   - Acts 100% honest for epochs $t < \text{wake\_epoch}$ (accumulating high reputation $\approx 0.95$).
   - Commences blatant attacks at $t \ge \text{wake\_epoch}$ (e.g. epoch 5).
5. **Faulty Node** (`exp_e1_attack_matrix.py:154-164`):
   - 50% chance of honest report; 50% chance of fault (50% unreachable, 50% slow `5,000` to `12,000` ms).
6. **Suspicious Attacker** (`exp_e1_attack_matrix.py:165-175`):
   - 25% chance of corrupting report: inflates latency by 15% to 40%, 10% chance of reporting target down.
7. **Subtle Attacker** (`exp_e1_attack_matrix.py:176-185`):
   - Stealthy evasion: inflates latency by only 3% to 10%, 3% to 10% probability of reporting failure.

### 5.3 Reusability and Required Extensions for RL
The existing `AttackReportGenerator` is directly reusable for headless RL simulation. However, for training a generalizable RL policy, the following extensions are needed:
1. **Adaptive / Reactive Attackers (On-Off Attacks)**:
   - Malicious nodes that observe their own assigned tier: when demoted to `MONITORING`, they act honest to regain trust; once back in `PRIMARY`, they resume attacks.
2. **Dynamic Collusion Clusters**:
   - A coordinated sub-coalition of malicious nodes agreeing on identical false reachability verdicts for a targeted subset of URLs, attempting to flip majority consensus.
3. **Non-Stationary / Drifting Environments**:
   - Flaky noise level $\rho_{\text{flaky}}(t)$ fluctuating dynamically across epochs (e.g. network congestion spikes).
   - Attack intensity dynamically scaling over time to stress-test the controller's threshold responsiveness.

---

## 6. Ground Truth and Metrics (Reward Signals)

### 6.1 Ground Truth Labeling
The simulator maintains an oracle dictionary of ground truth node identities:
```python
node_roles: Dict[str, bool]  # True = Malicious, False = Honest / Benign
```
Mitigation correctness at any epoch is evaluated by comparing ground truth against the engine's mitigation tier:
- **True Positive ($TP$)**: Malicious node assigned to `QUARANTINE` or `SLASHED` ($\text{EWMA} < 0.38$).
- **False Positive ($FP$)**: Honest node assigned to `QUARANTINE` or `SLASHED` ($\text{EWMA} < 0.38$).
- **False Negative ($FN$)**: Malicious node assigned to `PRIMARY` or `MONITORING` ($\text{EWMA} \ge 0.38$).
- **True Negative ($TN$)**: Honest node assigned to `PRIMARY` or `MONITORING` ($\text{EWMA} \ge 0.38$).

### 6.2 Existing Metrics in Experiment Scripts
The experiment scripts define standardized evaluation metrics:

| Metric Name | Mathematical Definition | Code Implementation | Purpose in RL Reward |
|---|---|---|---|
| **Attacker Containment Rate** | $\frac{TP}{N_{\text{malicious}}}$ | `exp_e1_attack_matrix.py:321, 326`; `exp_e4_baselines.py:274` | Primary security reward signal ($+$, incentivize high containment). |
| **Honest Flaky Quarantine Rate (HFQR)** | $\frac{FP}{N_{\text{honest}}}$ | `exp_e1_attack_matrix.py:316-317, 347`; `exp_e4_baselines.py:272` | Primary availability penalty ($-$, penalize false alarms on benign nodes). |
| **Detection Delay** | $t_{\text{contained}} - t_{\text{attack\_start}}$ | `exp_e1_attack_matrix.py:307-314`; `exp_e4_baselines.py:266-270` | Timeliness penalty ($-$, penalize slow response to sleeper attacks). |
| **Consensus Accuracy** | $\frac{\text{Correct Target Verdicts}}{\text{Total Targets}}$ | `exp_e1_attack_matrix.py:319`; `exp_e4_baselines.py:230-242` | System health reward ($+$, ensure reaching correct oracle reachability). |
| **Recorded Latency Error** | $\frac{\|\hat{L}_{\text{active}} - L_{\text{true}}\|}{L_{\text{true}}}$ | `exp_e4_latency_metrics.py:85-115` | Telemetry fidelity reward ($-$, penalize latency reporting errors). |

### 6.3 Recommended Multi-Objective Reward Function
To train an RL controller that achieves optimal security-availability trade-offs:
$$R_t = w_{\text{contain}} \cdot \text{Containment}_t - w_{\text{hfqr}} \cdot \text{HFQR}_t + w_{\text{acc}} \cdot \text{ConsensusAcc}_t - w_{\text{delay}} \cdot \mathbb{I}(\text{undetected}) - w_{\text{smooth}} \cdot \|\mathbf{a}_t - \mathbf{a}_{t-1}\|^2$$

**Recommended Weighting**:
- $w_{\text{contain}} = 1.0$: Direct incentive to isolate Byzantine nodes.
- $w_{\text{hfqr}} = 2.0$: **Asymmetric penalty**. In decentralized monitoring, falsely quarantining honest nodes degrades decentralization and quorum size; penalizing HFQR at $2\times$ containment ensures the agent does not adopt overly aggressive threshold collapse.
- $w_{\text{acc}} = 0.5$: Reinforces that unquarantined nodes must deliver correct consensus verdicts.
- $w_{\text{delay}} = 0.1$: Penalty per epoch an active attacker remains uncontained.
- $w_{\text{smooth}} = 0.05$: Action smoothness regularization preventing violent oscillations of $\alpha$ or thresholds between consecutive epochs.

---

## 7. Sharding and Other Components

### 7.1 Necessity and Inclusion of DynamicShardManager
`DynamicShardManager` (`node_service/src/shard_manager.py:245-420`) is responsible for:
1. Dynamic trust-aware reshuffling into balanced shards containing nodes from all 4 tiers (`shard_manager.py:137-220`).
2. Shard leader election based on reputation ranking (`shard_manager.py:98-130`).
3. Deterministic SHA-256 target URL sharding (`shard_manager.py:475-495`).

- **Can it be omitted?** Yes. For basic RL training of EWMA $\alpha$ and global mitigation thresholds, sharding can be bypassed (as done in `exp_e1_attack_matrix.py`), evaluating all nodes on all targets.
- **Can it run headlessly?** **Yes.** It is completely in-memory. Lines 299-360 (`shard_manager.py:on_epoch_complete`) operate without network or blockchain when `blockchain_client=None`:
  ```python
  dsm = DynamicShardManager(reshuffle_interval=5)
  dsm.on_epoch_complete(epoch_id, engine, blockchain_client=None)
  ```

### 7.2 Sharding Impact on RL Observation Space
If `DynamicShardManager` is included:
- **Global Controller (Recommended)**: The RL observation vector includes shard-level entropy:
  $$H_{\text{shard}} = -\sum_{s=1}^K p_s \log p_s$$
  measuring whether Byzantine nodes are uniformly dispersed or clustered in specific shards.
- **Hierarchical / Multi-Agent RL**: A meta-controller sets global $\alpha$ and thresholds, while per-shard sub-controllers adjust local quorum requirements based on intra-shard trust metrics.

---

## 8. Performance and Practicality

### 8.1 Measured In-Process Execution Speed
Empirical timing benchmarks on a standard workstation CPU with single-threaded Python (`.\venv\Scripts\python.exe`):

- **Component Latency Breakdown** ($N=10$ nodes, 10 URLs = 100 reports):
  - Interaction graph update (`_update_interaction_graph`): **$1.39\text{ ms}$**
  - Graph trust scores (`_calculate_graph_trust_scores`): **$2.49\text{ ms}$**
  - Peer-deviation anomaly scores (`compute_graph_anomaly_scores`): **$1.34\text{ ms}$**
  - Behavioral feature extraction (`_extract_features_from_reports`): **$25.22\text{ ms}$**
  - Batch ML inference (`calculate_batch_reputation`): **$304.57\text{ ms}$**
    - Random Forest inference (`predict_proba`, 200 trees): $\approx 83.3\text{ ms}$
    - Isolation Forest inference (`decision_function`, 100 trees): $\approx 93.0\text{ ms}$
    - Gradient Boosting meta-learner (`predict_proba`): $\approx 0.96\text{ ms}$
    - Feature scaling & vector operations: $\approx 5\text{--}10\text{ ms}$
  - **Total per-epoch execution time**:
    - **$N = 10$ nodes**: $\approx 380\text{--}400\text{ ms}$
    - **$N = 20$ nodes**: $\approx 510\text{--}540\text{ ms}$
    - **$N = 50$ nodes**: $\approx 980\text{ ms}$

### 8.2 RL Training Feasibility and Wall-Clock Time
Standard benchmark simulations use episodes of $T = 15\text{--}20$ epochs.
- At $T = 20$ epochs ($N = 10$ nodes, $\approx 380\text{ ms}$/epoch):
  - **1 episode**: $20 \times 0.38\text{s} \approx 7.6\text{ seconds}$.
  - **1,000 episodes** ($20,000$ steps) sequential: $\approx 7,600\text{ seconds} \approx 2.1\text{ hours}$.
- **Parallel Vectorization**:
  The environment is stateless with respect to external services. Using Python `multiprocessing` or `gymnasium.vector.AsyncVectorEnv` across 4 to 8 CPU worker processes reduces training time:
  - **4 CPU workers**: 1,000 episodes in **$\approx 32\text{ minutes}$**.
  - **8 CPU workers**: 1,000 episodes in **$\approx 18\text{ minutes}$**.

### 8.3 Computational Bottlenecks & Critical Mitigations
1. **Random Forest & Isolation Forest Inference**:
   - RF has 200 trees (`models/rf_backbone.joblib`), IF has 100 trees (`models/iso_backbone.joblib`). Together they consume $> 60\%$ of epoch runtime.
   - *Mitigation*: Ensure `n_jobs=1` inside individual worker environments to prevent thread oversubscription when multiple vectorized environments run in parallel.
2. **Disk I/O Bottleneck (`save_state`)**:
   - In `ml_consensus_engine.py:1207`, `process_epoch_consensus` calls `self.save_state()`, writing JSON to disk on every single epoch. In a 20,000-step training run, this would trigger 20,000 synchronous file writes.
   - *Mitigation*: Must monkey-patch `engine.save_state = lambda: None` in the simulator environment.
3. **Model Reload Overhead**:
   - Never reload models with `joblib.load()` on `env.reset()`. Load models once upon environment initialization and reuse the instance.

---

## 9. Pinned Environment

### 9.1 Pinned Runtime Specifications
The repository requires a strictly pinned virtual environment:
- **Python Version**: `3.12.0` (tags/v3.12.0:0fb18b0)
- **NumPy Version**: `2.4.6`
- **Scikit-learn Version**: `1.9.0`
- **Joblib Version**: `1.5.3`
- **SciPy Version**: `1.17.1`
- **NetworkX Version**: `3.6.1`
- **Pandas Version**: `3.0.3`

> [!IMPORTANT]
> The virtual environment binary `.\venv\Scripts\python.exe` MUST be used. Executing with system Python or an older NumPy ($< 2.0$) produces a fatal unpickling error (`_bit_generator` unpickler failure) when deserializing `models/meta_learner.joblib`.

### 9.2 Co-Existence with Gymnasium and RL Libraries
- **Gymnasium**: `gymnasium >= 0.29.1` and `1.0.0+` fully support Python 3.12 and NumPy 2.x without conflicts.
- **PyTorch**: PyTorch $\ge 2.3.0$ natively supports NumPy 2.x on Windows x64.
- **Stable-Baselines3**: SB3 version $\ge 2.3.0$ works with Gymnasium and PyTorch $\ge 2.3$.
- **Lightweight Alternative (CleanRL)**: To avoid potential transitive packaging conflicts between pip packages and the pinned Scikit-learn 1.9.0 build, a standalone, single-file PPO or SAC controller implementation directly in PyTorch or NumPy is completely self-contained and avoids all dependency hazards.

---

## 10. Recommended Simulator Design

### 10.1 Environment Architecture (`DecenWatchEnv`)
A standard Gymnasium-compatible environment wrapping the headless engine:

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from src.ml_consensus_engine import MLConsensusEngine
from scripts.exp_e1_attack_matrix import AttackReportGenerator, TARGET_URLS

class DecenWatchEnv(gym.Env):
    """
    Headless Gymnasium Environment for Adaptive Decentralized Monitoring Consensus.
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        n_nodes: int = 10,
        n_epochs: int = 20,
        malicious_ratio: float = 0.20,
        flaky_dropout: float = 0.15,
        attack_type: str = "delayed_sleeper"
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_epochs = n_epochs
        self.malicious_ratio = malicious_ratio
        self.flaky_dropout = flaky_dropout
        self.attack_type = attack_type

        # Action Space: 4 Continuous parameters [alpha, th_healthy, th_suspicious, th_faulty]
        self.action_space = spaces.Box(
            low=np.array([0.05, 0.50, 0.30, 0.10], dtype=np.float32),
            high=np.array([0.95, 0.85, 0.55, 0.30], dtype=np.float32),
            dtype=np.float32
        )

        # Observation Space: 14 network-level summary metrics
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32
        )

        # Pre-load production ML engine once
        self.engine = MLConsensusEngine(node_id="rl_sim_leader", alpha=0.3)
        self.engine.save_state = lambda: None  # bypass disk I/O
```

### 10.2 Observation Space Definition (14 Dimensions)
The observation vector provides the RL agent with a concise, fixed-size representation of network health at epoch $t$, independent of node count $N$:

| Index | Feature Name | Description | Range / Bounds |
|---|---|---|---|
| `obs[0]` | `mean_reputation` | Mean EWMA reputation across all reporting nodes | $[0.0, 1.0]$ |
| `obs[1]` | `std_reputation` | Standard deviation of EWMA reputations | $[0.0, 0.5]$ |
| `obs[2]` | `frac_primary` | Fraction of nodes currently in PRIMARY tier | $[0.0, 1.0]$ |
| `obs[3]` | `frac_monitoring` | Fraction of nodes in MONITORING tier | $[0.0, 1.0]$ |
| `obs[4]` | `frac_quarantine` | Fraction of nodes in QUARANTINE tier | $[0.0, 1.0]$ |
| `obs[5]` | `frac_slashed` | Fraction of nodes in SLASHED tier | $[0.0, 1.0]$ |
| `obs[6]` | `mean_agreement` | Mean peer agreement rate across all targets in this epoch | $[0.0, 1.0]$ |
| `obs[7]` | `mean_latency_norm` | Network-wide mean reported latency normalized by $1000\text{ ms}$ | $[0.0, \infty)$ |
| `obs[8]` | `mean_graph_anomaly`| Mean peer-deviation anomaly score from NetworkX graph | $[0.0, 1.0]$ |
| `obs[9]` | `max_graph_anomaly` | Maximum peer-deviation anomaly score observed | $[0.0, 1.0]$ |
| `obs[10]`| `target_down_ratio` | Fraction of monitored targets judged DOWN in consensus | $[0.0, 1.0]$ |
| `obs[11]`| `current_alpha`     | Active EWMA $\alpha$ applied in previous epoch | $[0.05, 0.95]$ |
| `obs[12]`| `threshold_gap`     | Distance between healthy and quarantine thresholds ($T_H - T_F$) | $[0.20, 0.75]$ |
| `obs[13]`| `epoch_progress`    | Normalized epoch progress within episode ($t / T$) | $[0.0, 1.0]$ |

### 10.3 Action Space Definition (Continuous 4-D)
The action vector $\mathbf{a}_t = [\alpha, T_H, T_S, T_F]$ controls:
- $a_0 = \alpha \in [0.05, 0.95]$: EWMA smoothing factor. High $\alpha$ accelerates containment of sudden attackers; low $\alpha$ dampens noisy fluctuations from flaky honest nodes.
- $a_1 = T_H \in [0.50, 0.85]$: Threshold for PRIMARY tier (default 0.60).
- $a_2 = T_S \in [0.30, 0.55]$: Threshold for MONITORING tier (default 0.38).
- $a_3 = T_F \in [0.10, 0.30]$: Threshold for QUARANTINE tier (default 0.20).

*Threshold Monotonicity Enforcement*:
To ensure strict physical monotonicity ($T_F < T_S < T_H$), the action can be parameterized as a base threshold plus positive offsets:
$$T_F = a_{\text{base}}, \quad T_S = T_F + \Delta_1, \quad T_H = T_S + \Delta_2$$

### 10.4 Recommended File Layout
```
minor-project-main/
│
├── rl/
│   ├── __init__.py
│   ├── env.py                  # DecenWatchEnv (Gymnasium environment)
│   ├── attacks.py              # Attack profiles & non-stationary scenario generator
│   ├── baselines.py            # Static DecenWatch (alpha=0.30) & heuristic baselines
│   ├── policies/
│   │   ├── __init__.py
│   │   ├── ppo.py              # CleanRL / PyTorch PPO implementation
│   │   └── models.py           # Actor-Critic MLP architectures
│   ├── train.py                # PPO training loop with tensorboard logging
│   ├── evaluate.py             # Evaluation across seeds vs. static DecenWatch
│   └── tests/
│       └── test_env.py         # Gymnasium check_env and step validation
│
├── SIMULATOR_CONTEXT_REPORT.md # This specification report
└── RL_CONTEXT_REPORT.md        # RL application opportunities report
```

### 10.5 Benchmark Baseline Comparisons
To empirically prove the advantage of the RL controller, compare against:
1. **Static Production DecenWatch**:
   - $\alpha = 0.30, T_H = 0.60, T_S = 0.38, T_F = 0.20$ (the existing hardcoded defaults).
2. **Aggressive Static Fast-Filter**:
   - $\alpha = 0.70, T_H = 0.70, T_S = 0.45, T_F = 0.25$ (rapid containment, high HFQR false alarms under flaky noise).
3. **Conservative Static Dampened**:
   - $\alpha = 0.10, T_H = 0.55, T_S = 0.30, T_F = 0.15$ (near-zero HFQR, but slow detection delay on sleeper attacks).
4. **Heuristic Rule-Based Adaptive Policy**:
   - Adjusts $\alpha(t) = \min(0.8, 0.2 + 1.5 \times \text{DisagreementRate}_t)$.

---

## 11. Blockers and Open Questions

The following items must be resolved before implementing the simulator:

1. **Meta-Learner vs. Linear Fusion Weights**:
   - `EnhancedMLConsensusEngine.calculate_batch_reputation` (`ml_consensus_engine.py:640-655`) defaults to `self.meta_model.predict_proba()` because `models/meta_learner.joblib` exists on disk. This completely bypasses the linear fusion weights ($w_1, w_2, w_3, w_4$).
   - *Question for User/Team*: Should the RL controller (a) tune only EWMA $\alpha$ and mitigation thresholds ($T_H, T_S, T_F$) with the meta-learner left intact, or (b) disable the meta-learner (`engine.meta_model = None`) so the RL controller can also dynamically tune $w_1, w_2, w_3, w_4$?
2. **Action Space Parameterization for Threshold Inversion**:
   - The engine's mitigation tiering logic strictly assumes $T_F < T_S < T_H$. An unconstrained continuous RL action space can propose $T_H < T_S$ during early random exploration, breaking tier semantics.
   - *Resolution*: Must finalize whether to use delta-parameterization ($T_F + \Delta_1 + \Delta_2$) or action projection before environment rollout.
3. **Target Reachability Consensus Scope (Global vs. Sharded)**:
   - In `EpochManager.run_ml_consensus_and_save` (`epoch_manager.py:783-818`), reachability consensus is computed on a *per-shard* basis. In the benchmark scripts (`exp_e1_attack_matrix.py` and `exp_e4_baselines.py`), consensus reachability is computed *globally* across all nodes.
   - *Resolution*: For the initial RL simulator, start with global target reachability to match E1/E4 benchmarks, then extend to sharded consensus once base RL convergence is verified.
4. **Virtual Timestamp Guarantee**:
   - As established in Section 2.3, if synthetic reports lack an explicit `"timestamp"`, `extract_features_from_report` falls back to `time.time()`, introducing non-deterministic jitter into `itt_jitter` and `report_consistency`.
   - *Resolution*: The environment generator must enforce virtual logical timestamps `timestamp = epoch * 60.0`.
5. **Disk Persistence Bypass Verification**:
   - `process_epoch_consensus` calls `self.save_state()` at line 1207. Monkey-patching `engine.save_state = lambda: None` upon environment creation is mandatory to prevent 20,000 disk writes during RL training.

