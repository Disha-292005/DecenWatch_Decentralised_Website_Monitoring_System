# Phase 0: Code Discovery Report

This document records the exhaustive repository audit across all `.py`, `.sol`, `.js`, `.json`, `.md`, and configuration files to identify architectural components, on/off switches, dynamic difficulty / adaptation mechanisms, dataset provenance, and simulator implementations.

---

## 1. Architectural Component Inventory

| Component ID | Component | Present | File:Line | Existing On/Off Switch? | How Disabled for Ablation | Default Value |
|---|---|---|---|---|---|---|
| C1 | ML Malicious-Probability Scoring (RF + IF + GB Meta-Learner + Graph) | Yes | `node_service/src/ml_consensus_engine.py:463-475`, `performance_testing/run_eval.py:380-410` | No | Flag `ABLATION_NO_ML=1`: Malicious probability fixed at constant 0.0 for all nodes (P(honest)=1.0). | Enabled (RF + IF + GB scoring active) |
| C2 | Non-ML Trust Engine / Rule-Based Trust Path | Yes | `node_service/src/ml_consensus_engine.py:468-475`, `blockchain/contracts/ProofOfReputation.sol:117-135` | No (acts as fallback in engine) | Evaluated as the alternative fallback path in `MLConsensusEngine` or smart contract `monitoringTrust`. | Active fallback when meta-learner is absent |
| C3 | Reputation Computation | Yes | `node_service/src/ml_consensus_engine.py:477-485`, `blockchain/contracts/ProofOfReputation.sol:117-140` | No | Retained across configurations; in bare baseline (A8), consensus is simple unweighted majority. | Enabled (composite PoR score) |
| C4 | EWMA Smoothing ($\alpha$) | Yes | `node_service/src/ml_consensus_engine.py:784-798` | Yes (`os.getenv('EWMA_ALPHA', '0.3')`) | Flag `ABLATION_NO_EWMA=1` sets $\alpha = 1.0$ (current epoch raw score used directly without historical smoothing). | $\alpha = 0.3$ |
| C5 | Mitigation Policy (Quarantine, Slashing, Exclusion) | Yes | `node_service/src/ml_consensus_engine.py:756-782`, `blockchain/contracts/ProofOfReputation.sol:275-315` | No | Flag `ABLATION_NO_MITIGATION=1`: All nodes bypass quarantine/slashing and remain in ALLOW tier. | Enabled (ALLOW, WARN, QUARANTINE, SLASHED tiers active) |
| C6 | Sharding Mechanism & Shard Count Rule | Yes | `node_service/src/shard_manager.py:134-136` (`k = max(1, n // 5)`) | No | Flag `ABLATION_NO_SHARDING=1`: Forces single shard ($k=1$) containing all nodes and monitored websites. | Enabled ($k = \max(1, \lfloor N/5 \rfloor)$, capped at max 6) |
| C7 | Reputation-Ranked Interleaved / Round-Robin Shard Assignment | Yes | `node_service/src/shard_manager.py:155-182` | No | Flag `ABLATION_NO_REP_ASSIGN=1`: Seeded uniform random permutation of nodes into $k$ shards. | Enabled (Nodes sorted descending by reputation, round-robin distributed) |
| C8 | Reputation-Based Leader Election | Yes | `node_service/src/shard_manager.py:92-117` | No | Flag `ABLATION_NO_REP_LEADER=1`: Leader selected uniformly at random within each shard (seeded). | Enabled (Highest reputation member in shard elected leader) |
| C9 | Report Batching | Yes | `node_service/src/epoch_manager.py:120-160` | No | Maintained as epoch-length report grouping across runs. | Enabled (Reports grouped per epoch) |
| C10 | Caching Layers | Yes | `performance_testing/run_eval.py:22-54` (model cache), `63-76` (SQLite isolation), `83-108` (ABI cache), `113-148` (blockchain read caches) | No | Held constant across all ablation runs to prevent artifactual drift. | Enabled |
| C11 | Adversary Injection (Anomaly-generating & Sleeper Nodes) | Yes | `performance_testing/run_eval.py:285-286, 348-351`, `generate_paper_results.py:75-120` | Yes (configured via attack rate parameter) | Controlled injection per experiment series (honest baseline at 0%, default attack at 20%). | Configurable attack fraction (0% to 50%) |
| C12 | Blockchain Commit Path | Yes | `node_service/src/blockchain_client.py:220-350`, `performance_testing/run_eval.py:388-390`, `ProofOfReputation.sol:200-240` | No | Mined block validation and transaction submission to smart contract. | Enabled |
| C13 | Chapter 4 Simulator | Yes | `2ndUDScalability_Malicious.ipynb` (cells 1 & 2), `scripts/cell2_code.py:1-477` | Yes (`mode` in `["pow", "pos", "ml_reputation"]`, `ML_DETECTION=True/False`) | Controlled via mode and module parameters. | 30 miners, 800 blocks, epoch 80, seeds 0-3, shards 1-10 |

---

## 2. Dynamic Difficulty Adjustment and Adaptive Mechanisms Search

A mandatory case-insensitive search was executed across the entire repository for the following terms:
`difficulty`, `retarget`, `target_bits`, `nonce`, `hashrate`, `mining`, `adaptive`, `dynamic threshold`, `threshold` adaptation, `split`, `merge`, `rebalance`, `load balanc`, `online learning`, `partial_fit`, `retrain`.

### Search Hits and Interpretations

1. **`difficulty`**:
   - `ML_MINOR/generate_hard_dataset.py:137`: Comment describing dataset generation difficulty (`"30% obvious (same Beta params as training — baseline difficulty)"`). Not a runtime algorithm.
2. **`retarget`**:
   - 0 hits across all files.
3. **`target_bits`**:
   - 0 hits across all files.
4. **`nonce`**:
   - `run_scaling_experiments.py:138`, `performance_testing/run_eval.py:191, 204`: Standard Ethereum transaction account nonce used in Web3 transactions to prevent transaction collisions. Not a mining difficulty parameter.
5. **`hashrate`**:
   - 0 hits across all files.
6. **`mining`**:
   - `run_scaling_experiments.py:513`: Comment stating `# We simulate the leader of each shard executing consensus, mining a block, and submitting to blockchain`.
   - `PROJECT_DOCUMENTATION.md:340, 1518, 1628`: Text references describing shard leaders creating and storing SQLite block structures.
7. **`adaptive`**:
   - 0 hits across runtime code files.
8. **`dynamic threshold`**:
   - 0 hits across runtime code files.
9. **`split`**:
   - String manipulation methods (`peer_url.split(":")`, `args.malicious_nodes.split(",")`, `report.split("\n")`).
   - Machine learning dataset splitting (`train_test_split`, `80/20 stratified split`).
   - No shard split mechanism exists.
10. **`merge`**:
    - 0 hits in consensus or sharding logic.
11. **`rebalance`**:
    - 0 hits across runtime code files.
12. **`load balanc`**:
    - 0 hits across runtime code files.
13. **`online learning` / `partial_fit`**:
    - 0 hits across all files. ML models are fitted offline (`.fit()`); inference calls `.predict_proba()`.
14. **`retrain`**:
    - Offline retraining scripts (`scripts/retrain_wide_backbones.py`, `retrain_meta_learner.py`, `scripts/retrain_meta_with_real_graph.py`). No dynamic runtime retraining.

### Decision Rule D1 Finding
- **`C-DYN: NOT IMPLEMENTED`**
- Finding: Mining difficulty adjustment is a Proof-of-Work mechanism and appears exclusively in the PoW comparative baseline. The proposed framework does not contain an adaptive consensus/mining difficulty component, dynamic threshold adjustment, or shard split/merge engine.
- Consequence: Template D-NOT-FOUND (Section 8.6) is selected for thesis text. No difficulty-adjustment gain is claimed.

---

## 3. Decision Rule D2: Chapter Claims vs. Code Evidence

| Claim | Chapter Reference | Finding in Repository | Code Evidence / Line |
|---|---|---|---|
| (i) Dynamically changing reputation thresholds | Ch. 4, Sec. 4.4.3 | Partial / Fixed constants | `scripts/cell2_code.py:206-211`: Thresholds are static literals (`p >= 0.95` for slash, `p >= 0.85` for quarantine, `p >= 0.6` for warn). They do not adapt dynamically. |
| (ii) Dynamic load balancing | Ch. 4 | Not found | Sharding uses static round-robin interleaving (`miners_sorted[i::num_shards]`). No queue-depth or load-balancing logic exists. |
| (iii) Automatic shard split/merge | Ch. 5, Sec. 5.4 | Not found | `node_service/src/shard_manager.py:136`: Shard count is computed statically as $k = \max(1, \lfloor N/5 \rfloor)$. No runtime split or merge events exist. |
| (iv) Adaptive retry/transmission parameters | Ch. 4, Sec. 4.4.1 | Not found | No adaptive network retransmission or backoff mechanism exists in the codebase. |
| (v) ML models "keep learning" new attack patterns | Ch. 4, Sec. 4.4.2 | Not found | Models are trained once prior to simulation (`fit()`). No `partial_fit()` or streaming online model update is performed during execution. |

*Note: In accordance with Rule D2, these findings are recorded in `AUTHOR_NOTES.md` and are not used to edit existing chapter text.*

---

## 4. Decision Rule D3: Dataset Provenance Audit

- **Target Files**: `ripe_ping.json` and `ripe_http.json`.
- **Audit Result**: Neither file is present in the repository.
- **Actual Data Pipeline**:
  - Training datasets are generated synthetically via `generate_paper_results.py` (8,000 samples, 75% honest / 25% malicious with obvious, stealthy, and sleeper distributions) and `scripts/retrain_wide_backbones.py` (simulated report streams parameterized with measured latency distributions).
  - Runtime nodes probe target HTTP endpoints or simulate telemetry inside benchmark harnesses (`performance_testing/run_eval.py`).
- **Consequence**:
  - A prominent `PROVENANCE WARNING` is placed at the top of `AUTHOR_NOTES.md`.
  - Figure `F_R1_ripe_feature_distributions.*` is skipped in accordance with Rule D3.
  - Section 5.2.1.5 is authored using strictly canonical thesis facts, without fabricating RIPE row counts or empirical distributions.

---

## 5. Decision Rule D4: Chapter 4 Simulator Audit

- **Audit Result**: The Chapter 4 simulator is present in `2ndUDScalability_Malicious.ipynb` (Cell 2) and extracted in `scripts/cell2_code.py`.
- **Parameters**: 30 miners, 800 blocks per run, 80-block epochs, PoW / PoS / ML-Rep modes, seeds {0, 1, 2, 3}, shards {1, 2, 3, 5, 10}.
- **Execution Capability**: The simulator successfully runs using `final_miner_dataset.csv` generated by Cell 1 (`scripts/run_c1.py`).
- **Action**: Series P4 controlled ablation will be executed under Phase 2 and reported in Section 4.4.5.
