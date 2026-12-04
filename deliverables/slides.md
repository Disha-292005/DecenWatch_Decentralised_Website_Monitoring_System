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
| **1. Reputation Controller (`rl_v4`)** | PPO / LinUCB | Static grid (`alpha=0.20, off=+0.20` in `rl_v4`; `0.10, 0.60, +0.22` prod) | **NO-GO**: Best Static (`36.4524`) beats PPO Discrete (`34.8119`, diff `-1.6405`, 95% CI `[-2.1016, -1.1895]`). |
| **2. Gossip Fanout (`rl_gossip`)** | Evaluated only against baselines | Non-RL HTTP batching (`/reports/batch`) | **NON-RL GAIN**: `-98.0%` req/rep (`1.000` → `0.020` at `B=50`, `w2_results.json`); `3,800` → `380` POSTs/epoch (`w3_results.json`). |
| **3. Adaptive Probing (`rl_probe_v2`)** | PPO / LinUCB (corrected 4-term reward) | AIMD (`-31.2629`) / Uniform (`-33.1806`) | **NO-GO**: AIMD beat PPO (`-33.2217`) and LinUCB (`-33.6647`); `0/10` seeds beat AIMD, `10/10` PPO collapsed. |
| **4. Commit Timing (`perf/commit_sim`)** | Evaluated only against baselines | Periodic epoch settlement | **Evaluated vs Baselines Only**: No RL trained (no serialized JSON result). |
| **5. Early-Exit Gating (`w4_results.json`)** | Evaluated only against baselines | Full static ensemble | **NO RL ADVANTAGE**: Candidate inference is `211.9 µs` (`0.21 ms`) per 20-node batch (`perf/results/w4_results.json`). |
| **6. Closed-Loop Reactive Attacker (`rl_v4`)**| Reactive attacker in `rl_v4` | `best_static` vs `ppo_discrete` | **NO-GO**: `0.0%` containment for both `best_static` (`-0.2727` reward) and `ppo_discrete` (`-0.1807` reward). |

*Takeaway*: Evaluated across five decision points, RL achieved no win over static baselines. A closed-loop RL controller on the v3 detector (10 seeds discrete, 10 continuous, plus a bandit, against reactive attackers) did not beat the best static configuration (reward difference: -1.6405, 95% bootstrap CI: [-2.1016, -1.1895] read from `rl_v4/artifacts/evaluation_results.json`; Discrete PPO mean 34.8119 vs Best Static 36.4524). While the RL reference static was $\alpha=0.20, \text{offset}=+0.20$, the subsequent static grid search on TRAIN+VAL selected **$\alpha=0.10, T_S=0.60, \text{offset}=+0.22$ ($T_H=0.82, T_F=0.42$)** as the production operating point (matching `configs/operating_point.json`). Safety was strictly prioritized over catch rate: zero non-malicious false quarantine on TRAIN+VAL (32.53% containment) vs 41.35% on HELDOUT. Note that "per-attack static" scored 34.8248, below best single static (36.4524), so it is not an upper reference. State that the RL reward was the simplified 4-term version (see `rl_v4/DEVIATIONS.md`). Candidate v4 was rejected due to worst honest node flag rate (see `models/candidate_v4/NOT_ADOPTED.md`). With 43/43 tests passing, all performance, security, and detection improvements came entirely from non-RL fixes and the supervised detector.

---

### Slide 5: Production Non-RL Fixes Shipped
**Robustness, Security, and Throughput Hardening on `perf-fixes`**

- **$10\times$ Network Broadcast Reduction**: Implemented `/reports/batch`, cutting HTTP POST volume from 3,800 to 380 requests/epoch ($N=20, W=10$).
- **Strict Receiver DoS Defense & Payload Limits**: Streaming body byte-counter aborts HTTP payloads $>1\text{ MB}$ with HTTP 413 even without `Content-Length`; malformed JSON rejected with HTTP 400. In-memory engine processes individual bloated reports $>64\text{ KB}$ without crashing.
- **Fail-Safe Peer Fallback**: Cached 404 responses per peer with a 10-minute TTL to prevent request flooding, adding per-request timeouts (2.0s) and continuation logic.
- **Deduplication Table Poisoning Fix**: Dedup key addition to `seen_reports` strictly gated behind cryptographic Ed25519 signature verification.
- **Epoch-Freeze Neutralization**: Current epoch derived purely from wall clock (`int(time.time() // epoch_duration)`); stale epochs and future freeze attacks are rejected without advancing `current_epoch` or pruning `seen_reports`, keeping honest telemetry accepted.
- **Full Verification**: 43/43 repository unit and integration tests passing.

---

### Slide 6: Candidate v3 Scale-Invariant Detector
**Shadow Mode Integration & Cluster Performance**

- **The Scale Invariance Breakthrough**: Replaced raw latency features with:
  - *Per-node relative latency*: divided by the node's own rolling median per URL.
  - *Peer-relative latency*: divided by peer consensus median per URL.
  - Preserved non-latency signals: reachability failure rate, majority agreement, and flip frequency.
- **Cryptographic Hash Verification**: SHA-256 of `model_v3.joblib` + `calibrator_v3.joblib` attested in report metadata; warnings logged on peer mismatch without consensus disruption.
- **Runtime Latency by Benchmark Source**:
  - *End-to-End Consensus Round Benchmark* [SRC: `deliverables/benchmarks.md`, Workload W1]: Measured at **+17.3 ms to +22.2 ms p50** overhead across full HTTP mesh networking and disk state persistence.
  - *Engine Micro-Benchmark* [SRC: `perf/final/REPORT.md`]: Measured at **+4.52 ms p50** engine overhead at $N=20$.
  - Post-cutover speedup ($1.23\times$, 148.7 ms to 121.5 ms p50 at $N=20$ in Workload W1 / Fig 8) applies only after legacy pipeline deprecation.
- **Simulation Cluster Results (60 Epochs, 20 Nodes, Seeded Demo - Simulation Only)** [SRC: `deliverables/demo_output.txt`]:
  - *Honest Safety (11 nodes)*: **0.00%** false quarantine rate; Cand v3 mean score 0.9931; worst single honest node flag rate dropped from 100% in v2 to **1.67%** (`node_2`, 1/60 epochs).
  - *Flaky Node Safety (3 nodes)*: **0.00%** false quarantine rate; Cand v3 mean score 0.9401 (never quarantined).
  - *Byzantine Containment*: Blatant quarantined at Epoch 3 (96.67%, score 0.0274), Flapping at Epoch 4 (95.00%, score 0.0349), Collusion pair at Epoch 5 (93.33%, score 0.0564), Periodic On-Off at Epoch 6 (91.67%, score 0.0899).
  - *Known Boundary*: Subtle drift escaped single-stage containment (0.00% quarantine, score 0.9746) due to uniform latency inflation without reachability flipping.
  - *Simulation Disclaimer*: The clean results ("4/4 caught, 0 false quarantine") reflect synthetic simulation runs; testnet deployments under real internet jitter will display wider variance.

---

### Slide 7: System Limitations & Boundaries
**Transparent Scope & Known Engineering Constraints**

- **Simulator-to-Real Gap**:
  - Detection results were validated in discrete-event cluster environments; live multi-region deployment across real cloud providers is required to evaluate organic wide-area internet latency tails.
- **Subtle Drift Boundary**:
  - In the 60-epoch demo, subtle drift escaped single-stage containment (0.00% quarantine, Cand v3 mean 0.9746) [SRC: `deliverables/demo_output.txt`]. Subtle latency inflation without reachability flipping evades single-stage containment; catching subtle drift requires a second-stage 20-epoch accumulated peer-relative rule.
- **Soak Test Scope**:
  - 300 epochs at 5 s interval (`25 minutes` total duration, `20` nodes) confirmed no crashes occurred, with measured steady memory growth of **29.57 KB/epoch** (8.66 MB total growth); does not prove asymptotic boundedness over multi-day continuous runs.
- **Candidate v4 Rejection**:
  - As documented in `models/candidate_v4/NOT_ADOPTED.md`, Candidate v4 was rejected because its worst honest node flag rate degraded to 28.33% (vs v3's 13.33%), failing non-negotiable safety criteria.
- **Smart Contract Multi-Epoch Boundary**:
  - Blockchain commit batching across multiple epochs was not shipped because `DecenWatch.sol` enforces sequential increment checks (`epoch == lastEpoch + 1`), which requires a contract upgrade.
- **Subtle Drift Boundary**:
  - In the 60-epoch demo, subtle drift escaped single-stage containment (0.00% quarantine, Cand v3 mean 0.9746) [SRC: `deliverables/demo_output.txt`]. Subtle latency inflation without reachability flipping evades single-stage containment; catching subtle drift requires a second-stage 20-epoch accumulated peer-relative rule.
- **Smart Contract Multi-Epoch Boundary**:
  - Blockchain commit batching across multiple epochs was not shipped because `DecenWatch.sol` enforces sequential increment checks (`epoch == lastEpoch + 1`), which requires a contract upgrade.

---

### Slide 9: RL Evaluation Outcome
**Preregistered Gates Across Six Decision Points**

- **Trained vs Baseline-Only**:
  - *Trained with RL*: **Reputation Controller** (`rl_v4`) and **Adaptive Probing** (`rl_probe_v2`).
  - *Evaluated only against baselines (no RL trained)*: **Closed-loop reactive attacker** (`rl_v4`), **Gossip fanout** (`rl_gossip` + `w2_results.json`/`w3_results.json`), **Commit timing** (`perf/commit_sim.py`), and **Early-exit gating** (`perf/results/w4_results.json`).
- **Reputation Controller (`rl_v4/artifacts/evaluation_results.json`)**:
  - PPO Discrete reward `34.8119` vs Best Static `36.4524` (diff `-1.6405`, 95% CI `[-2.1016, -1.1895]`); `1/10` seeds beat static, `8/10` collapsed.
- **Adaptive Probing (`rl_probe_v2/artifacts/evaluation_results.json`)**:
  - HELDOUT: AIMD `-31.2629` vs PPO `-33.2217` (delta `-1.9588` `[-2.1906, -1.7466]`) vs LinUCB `-33.6647` (delta `-2.4018` `[-2.6179, -2.1731]`); `0/10` seeds beat AIMD; `10/10` PPO collapsed.
  - *Caveat*: Small training budget (`36` episodes/seed PPO, `24` episodes/seed LinUCB).
- **Conclusion**: No RL policy beat the best tuned static or heuristic baseline; none is deployed. Improvements come from the supervised v3 detector (shadow mode), the static operating point in `configs/operating_point.json`, and non-RL fixes (batching, dedup, wall-clock epoch — with signature verification happening before the dedup key is stored).
- **Future Work**: Non-RL AIMD-style adaptive probing beat uniform probing on VAL (`-15.2885` vs `-17.9841`, gap `2.6957` `[2.5032, 2.8894]`; `rl_probe_v2/artifacts/gate_results.json`); longer RL training for probing.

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

