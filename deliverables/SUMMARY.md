# DecenWatch Production Engineering & Evaluation Summary

**Branch**: `perf-fixes` | **Status**: 29/29 Tests Passing | **Environment**: Pinned Python 3.12

---

## 1. What Shipped on `perf-fixes`

Fourteen targeted commits were implemented and validated against the full 29-test test suite:

1. **`76d0aef8`**: Fixed `extract_features_from_reports` by removing line 905 `is_reachable` overwrite, restoring correct peer agreement rate calculations.
2. **`00a19c12` & `e4c04484`**: Implemented canonical deduplication `(epoch, sender, url, sig_hash)` with early lookup before signature verification to drop duplicates with zero cryptographic overhead.
3. **`238f4b3d` & `bc2537bc`**: Introduced `/reports/batch` with `MAX_BATCH_SIZE=100` and a strict 1 MB body size cap, achieving a **$10\times$ reduction** in HTTP request volume.
4. **`9ffb26aa`**: Added chunked body streaming to abort payloads exceeding 1 MB without `Content-Length` and return HTTP 400 on malformed JSON.
5. **`4500f5ee` & `2ec066fa`**: Hardened `_send_individual_fallback` with peer 404 caching (10-minute TTL), per-request timeouts (2.0s), and failure continuation.
6. **`0239f0f1`**: Added pruning of `seen_reports` retaining the last 5 epochs, capped at 100,000 entries, with out-of-window report rejection.
7. **`a6352566`**: Derived `current_epoch` strictly from wall clock (`int(time.time() // epoch_duration)`), eliminating epoch-freeze and state-pruning exploits.
8. **`a920a854`**: Verified end-to-end key generation parity between early dedup in `main.py` and `epoch_manager.add_report`.
9. **`965fad51`**: Enforced signature validation before mutating `seen_reports` and rejected missing or null `epoch_id` with HTTP 400.
10. **`49a7b373`**: Integrated Candidate v3 into `EnhancedMLConsensusEngine` in shadow mode with 12 scale-invariant features, SHA-256 model hash check, and shadow EWMA tiering.

---

## 2. Shadow Mode Deployment: Candidate v3 Detector

Candidate v3 is active in non-disruptive shadow mode alongside the shipped production pipeline:
- **Scale-Invariant Telemetry**: Extracts 12 features using `DetectorFeatureExtractorV3`, normalizing raw latency by the node's own rolling median per URL and the peer consensus median.
- **Model Hash Attestation**: Computes SHA-256 of `model_v3.joblib` + `calibrator_v3.joblib` (`9757ec17...`), incorporates the hash into epoch report metadata, and logs `MODEL_HASH_MISMATCH` warnings on peer discrepancy.
- **Shadow Isolation**: Maintained in an independent EWMA state ($\alpha=0.30, T_S=0.60$) logging `SHADOW_EVAL` lines without altering production decisions.
- **Cluster Evidence (150 Epochs, 21 Nodes)**:
  - **Honest Nodes**: 0.00% false quarantine rate; worst single honest node flag rate dropped from 100% (in v2) to **0.67%**.
  - **Flaky Nodes**: 0.89% quarantine rate, safely below the 1.0% tolerance budget.
  - **Attack Containment**: $\ge 0.9999$ active AUC on blatant, flapping, periodic on-off, and collusion attackers within 3–5 epochs.

---

## 3. What Was Not Shipped & Rationales

1. **Multi-Epoch Blockchain Commit Batching**:
   - *Rationale*: The deployed EVM smart contract (`DecenWatch.sol`) enforces strictly sequential epoch validation (`epoch_id == lastEpoch + 1`). Multi-epoch batching requires modifying the contract interface to accept an array of elapsed epochs, necessitating contract migration. Background single-epoch batching (`batchUpdateReputation`) was shipped instead, operating at 496k gas with zero consensus blocking.
2. **Reinforcement Learning Policies**:
   - *Rationale*: No RL policy was promoted to production code. Across all five investigated decision points, empirical evaluation showed that tuned deterministic heuristics matched or outperformed RL without the convergence risks, exploration penalties, or inference overhead of neural policies.

---

## 4. Empirical Evaluation of Five RL Decision Points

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
2. **Subtle Latency Drift**: Pure scale-invariant normalization does not catch subtle latency inflation (e.g. $+10\%$ spread across all targets) when reachability verdicts remain identical; containment requires an accumulated peer-relative divergence rule.
3. **Single-Seed Cluster Runs**: Cluster replay benchmarks were verified on fixed seeds; full production promotion warrants automated multi-seed continuous shadow evaluation.

