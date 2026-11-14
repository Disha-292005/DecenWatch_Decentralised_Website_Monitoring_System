# DecenWatch: System Hardening, RL Evaluation, & Candidate v3 Shadow Mode
## Presentation & Technical Briefing Slides

---

### Slide 1: The Problem
**Decentralized Oracle Monitoring Under Byzantine Telemetry**

- **Decentralized SLA Validation**: Independent peer nodes monitor web infrastructure, submitting cryptographically signed uptime and latency telemetry to achieve BFT consensus.
- **The Threat Landscape**:
  - *Byzantine Telemetry*: Malicious nodes execute blatant false outages, flapping, periodic on-off cycling, coordinated collusion pairs, and subtle latency drift.
  - *Network Bottlenecks*: Unbatched full-mesh gossip generates $O(N^2 W) = 3{,}800$ HTTP POSTs per epoch for 20 nodes, saturating sockets and causing connection churn.
  - *Receiver Vulnerabilities*: Desynchronization exploits where forged future epochs freeze consensus and premature state pruning poisons deduplication tables.
- **The Core Objective**: Harden receiver and network layers, evaluate whether RL outperforms deterministic control, and deploy scale-invariant ML detection in shadow mode.

---

### Slide 2: The DecenWatch Architecture
**Multi-Layer Hybrid Consensus & Fault Mitigation Pipeline**

- **Cryptographic Telemetry Layer**: Nodes emit Ed25519-signed `MonitoringReport` payloads with canonical byte serialization and wall-clock timestamp replay prevention.
- **Batched Communication Fabric**: `/reports/batch` bundles peer telemetry with a 1 MB body-size streaming cap, 404 caching, and graceful per-request fallback.
- **Multi-Model Consensus Engine**:
  - Supervised Random Forest + Unsupervised Isolation Forest + Gradient Boosting Meta-Learner.
  - Vectorized batch reputation calculation coupled with Dynamic Graph Deviation Anomaly scoring.
- **4-Tier Mitigation Policy**: EWMA trust smoothing ($\alpha=0.30$) maps nodes into `PRIMARY` ($\ge 0.60$), `MONITORING`, `QUARANTINE`, and `SLASHED` ($\le 0.20$).
- **Asynchronous On-Chain Settlement**: `batchUpdateReputation` commits verified epoch state to EVM smart contracts in background transactions.

---

### Slide 3: Reinforcement Learning Evaluation Methodology
**Scientific Parity Protocol & Fair Comparison Rules**

- **High-Fidelity Simulation Environment**:
  - Discrete-event simulator modeling 20 nodes with heterogeneous base latencies (20–200 ms) and real network variances across 10 global target websites.
  - Comprehensive cached replay harness (`rl/cache_v2_data/`) evaluating 5 decision points over hundreds of seeds.
- **Evaluated Decision Domains**:
  1. Dynamic reputation smoothing factor $\alpha$ and threshold set $(T_H, T_S, T_F)$ adaptation.
  2. Adaptive gossip fanout and dynamic batch sizing.
  3. Dynamic probing scheduling across URLs.
  4. On-chain commit timing under synthetic gas price swings.
  5. Closed-loop adversarial attack generation.
- **Fair Comparison Rule**: Any static baseline received an identical tuning budget (grid search across $\alpha \in [0.05, 0.50]$ and offsets) on TRAIN seeds, tested strictly on held-out seeds.

---

### Slide 4: RL vs. Heuristic Baseline Results
**Empirical Findings Across All Five Decision Points**

| Decision Point | RL Architecture | Tuned Static / Heuristic Baseline | Outcome & Verdict |
| :--- | :--- | :--- | :--- |
| **1. Reputation Controller** | PPO / DQN policy | Static grid ($\alpha=0.30, T_S=0.60$) & PID | **Tuned Static Matches RL**: 0.00% honest false quarantine; RL suffered training instability. |
| **2. Gossip Fanout** | Contextual Bandit ($k$) | Deterministic batching ($B=100, 1\text{ MB}$) | **Deterministic Beats RL**: $10\times$ request reduction ($3,800 \to 380$) with zero exploration loss. |
| **3. Probing Scheduler** | RL target scheduler | Deterministic round-robin (5s interval) | **Deterministic Beats RL**: Guaranteed complete URL coverage without exploration blind spots. |
| **4. Commit Timing** | RL / Bellman DP | Periodic epoch settlement | **Static Settlement Matches RL**: Matches optimal DP within 3.5% without dynamic policy risk. |
| **5. Closed-Loop Attacker**| Adversarial RL | Domain heuristic generators | **Domain Modeling Beats RL**: Heuristics uncovered latency bias; RL produced high-churn noise. |

*Takeaway*: Deterministic engineering and domain-calibrated rules consistently match or outperform RL across all operational domains.

---

### Slide 5: Production Non-RL Fixes Shipped
**Robustness, Security, and Throughput Hardening on `perf-fixes`**

- **$10\times$ Network Broadcast Reduction**: Implemented `/reports/batch`, cutting HTTP POST volume from 3,800 to 380 requests/epoch ($N=20, W=10$).
- **Strict Receiver DoS Defense**: Streaming body byte-counter aborts payloads $>1\text{ MB}$ with HTTP 413 even without `Content-Length`; malformed JSON rejected with HTTP 400.
- **Fail-Safe Peer Fallback**: Cached 404 responses per peer with a 10-minute TTL to prevent request flooding, adding per-request timeouts (2.0s) and continuation logic.
- **Deduplication Table Poisoning Fix**: Dedup key addition to `seen_reports` strictly gated behind cryptographic Ed25519 signature verification.
- **Epoch-Freeze Neutralization**: Current epoch derived purely from wall clock (`int(time.time() // epoch_duration)`), eliminating forward-dated epoch manipulation.
- **Full Verification**: 29/29 repository unit and integration tests passing.

---

### Slide 6: Candidate v3 Scale-Invariant Detector
**Shadow Mode Integration & Cluster Performance**

- **The Scale Invariance Breakthrough**: Replaced raw latency features with:
  - *Per-node relative latency*: divided by the node's own rolling median per URL.
  - *Peer-relative latency*: divided by peer consensus median per URL.
  - Preserved non-latency signals: reachability failure rate, majority agreement, and flip frequency.
- **Cryptographic Hash Verification**: SHA-256 of `model_v3.joblib` + `calibrator_v3.joblib` attested in report metadata; warnings logged on peer mismatch without consensus disruption.
- **Empirical Cluster Results (150 Epochs, 21 Nodes)**:
  - *Honest Safety*: **0.00%** false quarantine rate; worst single honest node flag rate plummeted from 100% in v2 to **0.67%**.
  - *Flaky Tolerance*: **0.89%** quarantine rate (well under the 1.0% limit).
  - *Byzantine Detection*: $\mathbf{\ge 0.9999}$ active AUC on blatant, flapping, periodic on-off, and collusion attackers within 3–5 epochs.

---

### Slide 7: System Limitations & Boundaries
**Transparent Scope & Known Engineering Constraints**

- **Simulator-to-Real Gap**:
  - Detection results were validated in discrete-event cluster environments; live multi-region deployment across real cloud providers is required to evaluate organic wide-area internet latency tails.
- **Subtle Latency Drift Boundary**:
  - Subtle latency inflation (e.g. $+10\%$ across all targets) without reachability flipping is scale-invariant and evades single-epoch isolation ($0.00\%$ quarantine). Catching subtle drift requires a second-stage 20-epoch accumulated peer-relative rule.
- **Smart Contract Multi-Epoch Boundary**:
  - Blockchain commit batching across multiple epochs was not shipped because `DecenWatch.sol` enforces sequential increment checks (`epoch == lastEpoch + 1`), which requires a contract upgrade.

---

### Slide 8: Next Steps & Cutover Roadmap
**Path to Full Production Promotion**

- **Step 1: Testnet Shadow Soak**:
  - Run Candidate v3 in shadow mode on a public testnet deployment for 1,000+ epochs under live target monitoring.
- **Step 2: Automated Model Hash Consensus**:
  - Transition model hash checks from passive logging warnings to quorum-enforced consensus gating.
- **Step 3: Smart Contract Upgrade**:
  - Update `DecenWatch.sol` to support multi-epoch state roots (`elapsedEpochs[]`), unlocking 75% gas savings via multi-epoch commit batching.
- **Step 4: Active ML Cutover**:
  - Promote Candidate v3 from shadow mode to the primary reputation driver, deprecating legacy raw-latency classifiers.

