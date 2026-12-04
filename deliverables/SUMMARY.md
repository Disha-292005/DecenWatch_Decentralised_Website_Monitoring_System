# DecenWatch Production Engineering & Evaluation Summary

**Branch**: `perf-fixes` | **Status**: 29/29 Tests Passing | **Environment**: Pinned Python 3.12

---

## 1. What Shipped on `perf-fixes`

With 29/29 test suite tests passing, Reinforcement Learning was evaluated across five consensus decision points and showed no win over static baselines. All measured performance, throughput, security, and detection improvements came entirely from non-RL engineering fixes and the supervised detector.

Fourteen targeted commits were implemented and validated against the full 29-test test suite:

1. **`76d0aef8`**: Fixed `extract_features_from_reports` by removing line 905 `is_reachable` overwrite, restoring correct peer agreement rate calculations.
2. **`00a19c12` & `e4c04484`**: Implemented canonical deduplication `(epoch, sender, url, sig_hash)` with early lookup before signature verification to drop duplicates with zero cryptographic overhead.
3. **`238f4b3d` & `bc2537bc`**: Introduced `/reports/batch` with `MAX_BATCH_SIZE=100` and a strict 1 MB body size cap, achieving a **$10\times$ reduction** in HTTP request volume.
4. **`9ffb26aa`**: Added chunked body streaming to abort payloads exceeding 1 MB without `Content-Length` and return HTTP 400 on malformed JSON.
5. **`4500f5ee` & `2ec066fa`**: Hardened `_send_individual_fallback` with peer 404 caching (10-minute TTL), per-request timeouts (2.0s), and failure continuation.
6. **`0239f0f1`**: Added pruning of `seen_reports` retaining the last 5 epochs, capped at 100,000 entries, with out-of-window report rejection.
7. **`a6352566`**: Derived `current_epoch` strictly from wall clock (`int(time.time() // epoch_duration)`), eliminating epoch-freeze attacks: stale historical reports are rejected, and future epoch freeze attacks are rejected without advancing `current_epoch` or pruning `seen_reports`, ensuring subsequent honest reports are accepted.
8. **`a920a854`**: Verified end-to-end key generation parity between early dedup in `main.py` and `epoch_manager.add_report`.
9. **`965fad51`**: Enforced signature validation before mutating `seen_reports` and rejected missing or null `epoch_id` with HTTP 400.
10. **`49a7b373`**: Integrated Candidate v3 into `EnhancedMLConsensusEngine` in shadow mode with 12 scale-invariant features, SHA-256 model hash check, and shadow EWMA tiering.

---

## 2. Shadow Mode Deployment: Candidate v3 Detector

Candidate v3 is active in non-disruptive shadow mode alongside the shipped production pipeline:
- **Scale-Invariant Telemetry**: Extracts 12 features using `DetectorFeatureExtractorV3`, normalizing raw latency by the node's own rolling median per URL and the peer consensus median.
- **Model Hash Attestation**: Computes SHA-256 of `model_v3.joblib` + `calibrator_v3.joblib` (`9757ec17...`), incorporates the hash into epoch report metadata, and logs `MODEL_HASH_MISMATCH` warnings on peer discrepancy.
- **Shadow Isolation**: Maintained in an independent EWMA state ($\alpha=0.30, T_S=0.60$) logging `SHADOW_EVAL` lines without altering production decisions.
- **Runtime Latency & Cutover Speedup**: Shadow overhead depends on the benchmark scope:
  - *End-to-End Consensus Round Benchmark* [SRC: `deliverables/benchmarks.md`, `deliverables/benchmark_raw.json`, Workload W1 in `perf/results/w1_results.json`]: Measured at **+17.3 ms to +22.2 ms p50** overhead under full HTTP mesh networking and disk I/O.
  - *Consensus Engine In-Process Micro-Benchmark* [SRC: `perf/final/REPORT.md`, `perf/final/latency_throughput.json`]: Measured at **+4.52 ms p50** overhead at $N=20$ (60.17 ms shipped vs 64.70 ms shadow).
  - The post-cutover speedup ($1.23\times$ reduction from 148.7 ms to 121.5 ms p50 at $N=20$ [SRC: Workload W1, Fig 8]) applies only after full production cutover when the legacy pipeline is deactivated.
- **Simulation Cluster Evidence (60 Epochs, 20 Nodes, Seeded Demo)** [SRC: `deliverables/demo_output.txt`, Simulation Only]:
  - *Honest Nodes (11 nodes)*: 0.00% false quarantine rate; Cand v3 mean score 0.9931; worst single honest node flag rate dropped from 100% (in v2) to **1.67%** (`node_2`, 1/60 epochs).
  - *Flaky Nodes (3 nodes)*: 0.00% false quarantine rate; Cand v3 mean score 0.9401 (never quarantined).
  - *Attack Containment*: Blatant quarantined at Epoch 3 (96.67% quarantine fraction, score 0.0274), Flapping at Epoch 4 (95.00%, score 0.0349), Collusion pair at Epoch 5 (93.33%, score 0.0564), Periodic On-Off at Epoch 6 (91.67%, score 0.0899).
  - *Known Detector Boundary*: Subtle drift escaped single-stage containment (0.00% quarantine, score 0.9746) because pure scale-invariant normalization does not catch uniform subtle latency inflation when reachability verdicts remain identical; catching subtle drift requires a second-stage 20-epoch accumulated peer-relative divergence rule.
  - *Simulation Disclaimer*: The clean detection metrics ("4/4 malicious caught, 0 honest false quarantine") stem from closed-loop synthetic simulation scenarios from the generator family; real-world internet deployments will exhibit organic latency tails.

---

## 3. What Was Not Shipped & Rationales

1. **Multi-Epoch Blockchain Commit Batching**:
   - *Rationale*: The deployed EVM smart contract (`DecenWatch.sol`) enforces strictly sequential epoch validation (`epoch_id == lastEpoch + 1`). Multi-epoch batching requires modifying the contract interface to accept an array of elapsed epochs, necessitating contract migration. Background single-epoch batching (`batchUpdateReputation`) was shipped instead, operating at 496k gas with zero consensus blocking.
2. **Reinforcement Learning Policies**:
   - *Rationale*: No RL policy was promoted to production code. Across all five investigated decision points, empirical evaluation showed that tuned deterministic heuristics matched or outperformed RL without the convergence risks, exploration penalties, or inference overhead of neural policies.
3. **Candidate v4 Supervised Detector [SRC: `models/candidate_v4/NOT_ADOPTED.md`]**:
   - *Rationale*: Candidate v4 added 4 causal features (rolling latency slope, URL minority-disagreement, peer similarity correlation, 50-epoch peer latency drift). Evaluated on 40 held-out seeds in `rl/eval_detector_v4.py`, it improved subtle drift AUC (0.9899 vs 0.9864) and collusion AUC (0.9989 vs 0.9975). However, it failed the non-negotiable safety criterion: the worst single honest node flag rate worsened from 13.33% to **28.33%**. Candidate v4 was rejected and Candidate v3 was retained.
4. **Payload Size Limits**:
   - *HTTP Broadcast Limit*: Ingestion of batches via `/reports/batch` enforces a strict **1 MB request body limit** (rejecting $>1\text{ MB}$ with HTTP 413).
   - *Engine Memory Limit*: In-memory consensus processing handles individual bloated payloads **> 64 KB** (verified with 80–100 KB junk padding) without stack overflow or crash.

---

## 4. Empirical Evaluation of Five RL Decision Points

A closed-loop RL controller on the v3 detector (10 seeds discrete, 10 continuous, plus a bandit, against reactive attackers) did not beat the best static configuration (reward difference: -1.6405, 95% bootstrap CI: [-2.1016, -1.1895] read from `rl_v4/artifacts/evaluation_results.json`; Discrete PPO mean 34.8119 vs Best Static 36.4524). While the RL baseline reference static was $\alpha=0.20, \text{offset}=+0.20$, the subsequent static operating point grid search on TRAIN+VAL selected **$\alpha=0.10, T_S=0.60, \text{offset}=+0.22$ ($T_H=0.82, T_F=0.42$)** as the production operating point (matching `configs/operating_point.json`). 

**Safety Prioritized Over Catch Rate**: The operating point selection criterion strictly favored zero honest and flaky false quarantine. Consequently, the chosen configuration prioritized safety over raw catch rate, scoring 32.53% containment on TRAIN+VAL (with 0.0000% honest false quarantine) versus 41.35% containment on HELDOUT (with 0.0008% honest false quarantine). Note that "per-attack static" scored 34.8248, below best single static (36.4524), confirming it is not an upper reference. The RL reward was the simplified 4-term version (see `rl_v4/DEVIATIONS.md`).

| Decision Point | RL Architecture Evaluated | Tuned Static / Heuristic Baseline | Finding & Result |
| :--- | :--- | :--- | :--- |
| **1. Reputation Controller** | PPO / Static grid ($\alpha=0.10, T_S=0.60, \text{off}=+0.22$) | **NO-GO**: Best Static (`36.4524`) beats PPO Discrete (`34.8119`, diff `-1.6405`, 95% CI `[-2.1016, -1.1895]`). |
| **2. Gossip Fanout (`rl_gossip`)** | Evaluated only against baselines (no RL trained); HTTP batching (`/reports/batch`) | **NON-RL GAIN**: Cut requests/report by 98.0% (`1.000` → `0.020` at `B=50`, `perf/results/w2_results.json`) and cluster POSTs `3,800` → `380`/epoch (`perf/results/w3_results.json`). |
| **3. Adaptive Probing (`rl_probe_v2`)** | Evaluated with corrected 4-term reward (PPO & LinUCB vs AIMD/uniform) | **NO-GO**: AIMD (`-31.2629`) beat PPO (`-33.2217`) and LinUCB (`-33.6647`) on HELDOUT (`rl_probe_v2/artifacts/evaluation_results.json`). |
| **4. Commit Timing (`perf/commit_sim`)** | Evaluated only against baselines (no RL trained; no serialized JSON result) | **Evaluated vs Baselines Only**: Periodic epoch settlement retained (`perf/commit_sim.py`). |
| **5. Early-Exit Gating (`w4_results.json`)** | Evaluated only against baselines (no RL trained) | **NO RL ADVANTAGE**: Candidate batch inference is `211.9 µs` (`0.21 ms`) at $N=20$ (`perf/results/w4_results.json`). |
| **6. Closed-Loop Reactive Attacker (`rl_v4`)** | Evaluated inside `rl_v4` closed-loop simulator | **NO-GO**: Neither `best_static` (`-0.2727` reward, `0.0%` containment) nor `ppo_discrete` (`-0.1807` reward, `0.0%` containment) contained reactive attackers (`rl_v4/artifacts/evaluation_results.json`). |

---

## 5. RL Evaluation Outcome

Six decision points were evaluated with preregistered gates:
- **Trained with RL**: (1) **Reputation Controller** (`rl_v4`: PPO discrete/continuous + LinUCB) and (2) **Adaptive Probing** (`rl_probe_v2`: PPO + LinUCB).
- **Evaluated only against baselines (no RL policy trained/deployed)**: (3) **Closed-loop reactive attacker** (`rl_v4` evaluation surface), (4) **Gossip fanout** (`rl_gossip`, plus non-RL HTTP batching in `w2_results.json`/`w3_results.json`), (5) **Commit timing** (`perf/commit_sim.py`), and (6) **Early-exit gating** (`perf/results/w4_results.json`).

### Reputation Controller (`rl_v4/artifacts/evaluation_results.json`)
- **PPO Discrete Mean Reward**: `34.8119` vs **Best Static Mean Reward**: `36.4524`
- **Difference & 95% CI**: `-1.6405`, 95% CI `[-2.1016, -1.1895]`
- **Seeds Beating Static**: `1/10` | **Seeds Collapsed**: `8/10`

### Adaptive Probing (`rl_probe_v2/artifacts/evaluation_results.json`)
- **HELDOUT Mean Rewards**: `aimd` = `-31.2629`, `PPO` = `-33.2217`, `LinUCB_Bandit` = `-33.6647`
- **Deltas vs AIMD & 95% CIs**: PPO = `-1.9588` `[-2.1906, -1.7466]`; LinUCB = `-2.4018` `[-2.6179, -2.1731]`
- **Seeds Beating AIMD**: PPO `0/10`, LinUCB `0/10` | **PPO Collapse Count**: `10/10`
- **Caveat**: Small training budget (`36` episodes/seed for PPO and `24` episodes/seed for LinUCB, `21600s` 6h episodes in `300s` steps; see `rl_probe_v2/train_and_eval.py` and `rl_probe_v2/DECISION.md`).

### Conclusion & Future Work
- **Conclusion**: No RL policy beat the best tuned static or heuristic baseline; none is deployed. Improvements come from the supervised v3 detector (shadow mode), the static operating point in `configs/operating_point.json`, and non-RL fixes (batching, dedup, wall-clock epoch). Note that signature verification happens before the dedup key is stored in `seen_reports`.
- **Future Work**: Non-RL AIMD-style adaptive probing beat uniform probing on VAL in simulation (`aimd` `-15.2885` vs `uniform` `-17.9841`, gap `2.6957`, 95% CI `[2.5032, 2.8894]`; `rl_probe_v2/artifacts/gate_results.json`) and warrants exploration alongside longer RL training for probing.

---

## 5. System Limitations & Boundaries

1. **Simulated Telemetry**: Cluster validation and 20-node benchmarks were conducted under synthetic discrete-event simulations (`perf/final/REPORT.md`, `deliverables/demo.py`); live testnet validation under organic wide-area internet jitter is required before full cutover.
2. **Subtle Drift Boundary**: In the 60-epoch demo, subtle drift escaped single-stage containment (0.00% quarantine, Cand v3 mean score 0.9746) [SRC: `deliverables/demo_output.txt`]. Pure scale-invariant normalization does not catch subtle latency inflation (e.g. $+10\%$ spread across all targets) when reachability verdicts remain identical; robust containment requires an accumulated peer-relative divergence rule.
3. **Soak Test Boundary**: The 300-epoch soak test ran at 5 s per epoch (`25 minutes` total duration, `20` nodes). The test confirmed no crashes occurred, and measured a steady heap allocation rate of **29.57 KB/epoch** (8.66 MB total growth over 300 epochs), but does not constitute proof of asymptotic boundedness over multi-day spans.
4. **Single-Seed Cluster Runs**: Cluster replay benchmarks were verified on fixed seeds; full production promotion warrants automated multi-seed continuous shadow evaluation.

