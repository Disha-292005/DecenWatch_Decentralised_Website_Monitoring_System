# Empirical Performance & Safety Benchmarks: DecenWatch

This document presents empirical benchmarks measured directly on the `perf-fixes` branch using the pinned environment. All values are direct measurements from real execution traces (recorded in `deliverables/benchmark_raw.json`).

---

## 1. Network Broadcast Efficiency: Unbatched vs. `/reports/batch`

Measured in a local cluster topology with $N=20$ nodes monitoring $W=10$ target websites per epoch.

| Metric | Unbatched Broadcast (`/report`) | Batched Broadcast (`/reports/batch`) | Improvement |
| :--- | :---: | :---: | :---: |
| **HTTP POSTs per Node per Epoch** | 190 | 19 | **$10\times$ reduction** (90.0%) |
| **Total Cluster POSTs per Epoch ($N=20, W=10$)** | 3,800 | 380 | **3,420 fewer requests/epoch** |
| **Peer Client Handling** | 1 request per probe | 1 request per peer per epoch | Bundled payload $\le 1\text{ MB}$ |
| **HTTP Overhead Status** | Connection churn, per-request TCP/TLS | Chunked streaming, single round-trip | Zero dropped packets |
| **Batch API Acceptance Verification** | N/A | HTTP 200 OK (10/10 accepted) | Verified via `TestClient` |

*Mechanism*: `peer_client.broadcast_report` bundles all $W$ monitoring reports for an epoch into a single POST to `/reports/batch` per peer, caching 404 responses for legacy peers with a 10-minute TTL to safely fall back to individual `/report` endpoints without broadcast storms.

---

## 2. End-to-End Consensus Round Latency ($N=20, W=10$, 30 Samples)

Measured across 30 consecutive consensus rounds processing 200 reports per epoch (20 nodes $\times$ 10 URLs). Latency includes feature extraction, ML inference (RF + IF + Meta-learner), EWMA reputation updates, graph anomaly scoring, and mitigation tier assignments.

| Pipeline Configuration | Mean Latency (ms) | p50 Latency (ms) | p95 Latency (ms) | Throughput (epochs/sec) |
| :--- | :---: | :---: | :---: | :---: |
| **Shipped Production Pipeline** | 160.67 ms | 150.07 ms | 229.95 ms | ~6.6 epochs/sec |
| **Candidate v3 (Shadow Mode Enabled)** | 183.82 ms | 172.23 ms | 261.92 ms | ~5.8 epochs/sec |
| **Net Shadow Overhead** | **+23.15 ms** | **+22.15 ms** | **+31.97 ms** | Minimal (~14% overhead) |

*Notes on Overhead*:
- The +22.15 ms (p50) overhead encompasses full 12-feature scale-invariant extraction via `DetectorFeatureExtractorV3` (per-node rolling medians and peer-consensus median normalization across 10 URLs), Platt calibration logistic transform, and shadow EWMA tiering ($\alpha=0.30, T_S=0.60$).
- At the production epoch window of 5 seconds, a 183.8 ms total consensus execution consumes only **3.7%** of the epoch duration, providing massive headroom for block creation and P2P propagation.

---

## 3. Duplicate Report & Replay Resilience

Verified using FastAPI `TestClient` and `EpochManager` state tracking with Ed25519-signed monitoring payloads.

| Test Step | Action | Endpoint | Response Code | Reports Accumulated | Deduplication Result |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Step 1** | Initial valid signed report from `node_retry_test` | `POST /report` | **200 OK** | 1 | Stored in `seen_reports` and `epoch_reports` |
| **Step 2** | Retried identical signed report (same signature & hash) | `POST /report` | **200 OK** | 1 | Dropped idempotently; **not double-counted** |
| **Step 3** | Direct call to `epoch_manager.add_report(payload)` | Internal API | `False` | 1 | Duplicate rejected by canonical key lookup |

*Safety Property*: Retrying reports in a batch or individual HTTP POSTs never double-counts peer telemetry or inflates voter consensus weights.

---

## 4. Wall-Clock Epoch Window & Freeze Attack Protection

Tested against an adversary submitting out-of-window Ed25519-signed reports in two distinct attack vectors:
1. **Case 1 (Stale Epoch Rejected)**: Adversary claims a historical epoch far in the past (`epoch_id = 10,000,000` vs wall-clock epoch `29,910,508`).
2. **Case 2 (Future Epoch Freeze Attack Rejected)**: Adversary claims a future epoch far ahead (`epoch_id = current_epoch + 1,000,000 = 30,910,508`) designed to prematurely advance `current_epoch` and trigger premature cache purging.

| Attack Vector | Claimed `epoch_id` | Receiver Action | `current_epoch` Mutation | `seen_reports` Pruning | Subsequent Honest Report Acceptance | Security Assertion |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Case 1: Stale Epoch Rejected** | `10,000,000` | Rejected (`add_report -> False`) | Strictly Unchanged (`29,910,508`) | No pruning | Accepted | **Protected**: Past epoch cannot inject backdated telemetry |
| **Case 2: Future Epoch Freeze Attack** | `30,910,508` | Rejected (`add_report -> False`) | Strictly Unchanged (`29,910,508`) | **Zero pruning** (sentinel intact) | **Accepted** (`add_report -> True`) | **Protected**: Future epoch cannot freeze consensus or drop seen reports |

*Vulnerability Mitigated*: Prior implementations allowed a report with a large forward-dated `epoch_id` to overwrite `self.current_epoch`, triggering premature pruning of `seen_reports` and desynchronizing consensus across the peer network. The wall-clock fix permanently prevents epoch-freeze and desynchronization attacks while ensuring legitimate reports within the window $[current - \text{EPOCH\_WINDOW\_SIZE}, current + 1]$ are cleanly accepted.

---

## 5. Summary Benchmark Comparison

| Category | Shipped Baseline | perf-fixes Hardened + Candidate v3 | Status |
| :--- | :---: | :---: | :---: |
| **Broadcast Protocol** | Unbatched ($W \times (N-1)$ POSTs) | Batched ($N-1$ POSTs via `/reports/batch`) | **$10\times$ fewer HTTP requests** |
| **Body Size / Batch Bounds** | Unbounded HTTP request bodies | Strictly capped (100 reports, 1 MB streaming limit) | **Enforces a 1 MB streaming body cap (HTTP 413) and wall-clock epoch windowing `[current - 5, current + 1]`** |
| **Deduplication Ordering** | Key added before signature check | Key added strictly after signature check | **Dedup key stored strictly after Ed25519 signature verification** |
| **Epoch Derivation** | Maximum received `epoch_id` | Pure wall-clock `int(time.time() // duration)` | **Rejects out-of-window epochs `[current - 5, current + 1]`** |
| **Consensus Shadow Latency** | 150.07 ms (p50) | 172.23 ms (p50) (+22.15 ms overhead; `deliverables/benchmark_raw.json`) | **Fits within 5s epoch window** |
| **Honest False Quarantine** | 0.00% | 0.00% (60-epoch seeded demo; worst honest node 1.67% flags, `deliverables/demo_output.txt`) | **Zero false quarantine in 60-epoch seeded simulation; 0.0008% HFQ on 200 HELDOUT scenarios (`configs/operating_point.json`)** |
| **Collusion Detection** | 0.00% quarantine (0.5000 AUC) | 93.33% quarantine in 60-epoch demo (`deliverables/demo_output.txt`); 0.9976 ROC-AUC on 40 HELDOUT seeds (`audit/v3_metrics_after_f01.json`) | **High synthetic collusion containment** |

