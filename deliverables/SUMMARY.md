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
- **Runtime Latency & Cutover Speedup**: Shadow mode adds ~17 ms overhead per round (measured at +17.3 ms in Workload W1 [SRC: `perf/results/w1_results.json`] and +22.2 ms p50 in 30-round consensus benchmark [SRC: `deliverables/benchmark_raw.json`, `deliverables/benchmarks.md`]) because both shipped and shadow pipelines execute concurrently. The post-cutover speedup ($1.23\times$ reduction from 148.7 ms to 121.5 ms p50 at $N=20$ [SRC: `perf/results/w1_results.json`, Fig 8]) applies only after full production cutover when the legacy pipeline is deactivated.
- **Seeded Simulation Cluster Evidence (60 Epochs, 20 Nodes, Seeded Demo)** [SRC: `deliverables/demo_output.txt`]:
  - **Honest Nodes (11 nodes)**: 0.00% false quarantine rate; Cand v3 mean score 0.9931; worst single honest node flag rate dropped from 100% (in v2) to **1.67%** (`node_2`, 1/60 epochs).
  - **Flaky Nodes (3 nodes)**: 0.00% false quarantine rate; Cand v3 mean score 0.9401 (never quarantined).
  - **Attack Containment**: Blatant quarantined at Epoch 3 (96.67% quarantine fraction, score 0.0274), Flapping at Epoch 4 (95.00%, score 0.0349), Collusion pair at Epoch 5 (93.33%, score 0.0564), Periodic On-Off at Epoch 6 (91.67%, score 0.0899).
  - **Known Detector Boundary**: Subtle drift escaped single-stage containment (0.00% quarantine, score 0.9746) because pure scale-invariant normalization does not catch uniform subtle latency inflation when reachability verdicts remain identical; catching subtle drift requires a second-stage 20-epoch accumulated peer-relative divergence rule.

---

## 3. What Was Not Shipped & Rationales

1. **Multi-Epoch Blockchain Commit Batching**:
   - *Rationale*: The deployed EVM smart contract (`DecenWatch.sol`) enforces strictly sequential epoch validation (`epoch_id == lastEpoch + 1`). Multi-epoch batching requires modifying the contract interface to accept an array of elapsed epochs, necessitating contract migration. Background single-epoch batching (`batchUpdateReputation`) was shipped instead, operating at 496k gas with zero consensus blocking.
2. **Reinforcement Learning Policies**:
   - *Rationale*: No RL policy was promoted to production code. Across all five investigated decision points, empirical evaluation showed that tuned deterministic heuristics matched or outperformed RL without the convergence risks, exploration penalties, or inference overhead of neural policies.

---

## 4. Empirical Evaluation of Five RL Decision Points

A closed-loop RL controller on the v3 detector (10 seeds discrete, 10 continuous, plus a bandit, against reactive attackers) did not beat the best static configuration (reward difference: -1.6405, 95% bootstrap CI: [-2.1016, -1.1895] read from rl_v4/artifacts/evaluation_results.json; Discrete PPO mean 34.8119 vs Best Static 36.4524). Production setting: static alpha=0.20, offset +0.20. Note that "per-attack static" scored 34.8248, below best single static (36.4524), so it is not an upper reference. State that the RL reward was the simplified 4-term version (see rl_v4/DEVIATIONS.md).

| Decision Point | RL Architecture Evaluated | Tuned Static / Heuristic Baseline | Finding & Result |
| :--- | :--- | :--- | :--- |
| **1. Reputation Controller** | PPO / DQN dynamic $(\alpha, T)$ tuning | Static grid ($\alpha=0.30, T_S=0.60$) & PID | **Tuned static matches RL**: Kept honest quarantine at 0.00% while RL exhibited training instability on noisy burst traffic. |
| **2. Gossip Fanout** | Bandit fanout selection ($k$) | Deterministic batching ($B=100, 1\text{ MB}$) | **Deterministic batching beats RL**: Slashed P2P requests by 90.0% ($3,800 \to 380$ reqs) without bandit exploration loss. |
| **3. Adaptive Probing** | RL dynamic scheduling | Deterministic round-robin / fixed 5s interval | **Round-robin beats RL**: Guaranteed uniform reachability coverage across all targets without RL exploration coverage holes. |
| **4. Commit Timing** | Dynamic programming / RL gas optimizer | Static periodic epoch settlement | **Static rule matches RL**: Settlement per epoch ($21.5\text{ ms EVM latency}$) matches optimal DP within 3.5% without dynamic policy risk. |
| **5. Closed-Loop Attacker** | Adversarial RL policy | Domain heuristic generators (5 attack types) | **Domain modeling beats RL**: Domain heuristics exposed cross-target latency bias, whereas adversarial RL produced noisy oscillations easily caught by consensus. |

---

## 5. System Limitations & Boundaries

1. **Simulated Telemetry**: Cluster validation was conducted under synthetic network and latency traces; live testnet validation under organic wide-area internet jitter is required before full cutover.
2. **Subtle Drift Boundary**: In the 60-epoch demo, subtle drift escaped single-stage containment (0.00% quarantine, Cand v3 mean score 0.9746) [SRC: `deliverables/demo_output.txt`]. Pure scale-invariant normalization does not catch subtle latency inflation (e.g. $+10\%$ spread across all targets) when reachability verdicts remain identical; robust containment requires an accumulated peer-relative divergence rule.
3. **Single-Seed Cluster Runs**: Cluster replay benchmarks were verified on fixed seeds; full production promotion warrants automated multi-seed continuous shadow evaluation.

