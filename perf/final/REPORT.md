# DecenWatch Final Performance & Verification Report

- **Execution Timestamp**: 2026-11-30 15:22:49
- **Overall Suite Status**: **ALL PASSED**
- **Active Detector**: Candidate v3 (`models/candidate_v3`)
- **Operating Point**: `alpha=0.10, T_S=0.60, offset=+0.22` (selected in Step 3)

## 1. Test Suite Pass / Fail Matrix

| Test Phase | Description / Target Scope | Status |
| :--- | :--- | :---: |
| **4.1 Unit Tests** | Parity, Causality, Hash Match, Calibration Monotonicity | **PASS** |
| **4.2 Replay Fidelity** | Simulator vs Real Engine (Max EWMA diff: 0.00e+00 < 1e-9) | **PASS** |
| **4.3 Cluster Evaluation** | 20 Nodes, 3 Seeds, 10 Behaviors (Catch epoch & FP checked) | **PASS** |
| **4.4 Stress & Robustness** | Fleet N=10/50, Wide Latency, 30% Churn, Packet Loss 0/5/20% | **PASS** |
| **4.5 Latency & Throughput** | Shipped vs Shadow vs Cutover (Overhead: 4.52 ms) | **PASS** |
| **4.6 Security Regressions** | Epoch Freeze, Replay, Signature, Oversized, Malformed, Hash Warning | **PASS** |
| **4.7 Soak Test** | 20 Nodes, 300 Epochs (Memory growth: 29.57 KB/epoch) | **PASS** |

## 2. Benchmark Summary Metrics

### 2.1 Replay Fidelity (4.2)
- Replay Tolerance: `< 1e-9`
- Maximum Measured Difference across 5 Scenarios x 60 Epochs: `0.0000e+00`
- Tier Decision Accuracy: `100.0%`

### 2.2 Latency & Throughput (4.5)
| Fleet Size | Shipped Baseline (p50 / p95) | Shadow Mode (p50 / p95) | Cutover Candidate (p50 / p95) | Measured Shadow Overhead |
| :--- | :---: | :---: | :---: | :---: |
| N=10 | 58.03 ms / 60.18 ms | 60.71 ms / 63.84 ms | 60.93 ms / 62.28 ms | +2.67 ms |
| N=20 | 60.17 ms / 62.03 ms | 64.70 ms / 76.85 ms | 63.82 ms / 68.88 ms | +4.52 ms |
| N=50 | 67.82 ms / 70.59 ms | 75.89 ms / 77.04 ms | 75.49 ms / 78.35 ms | +8.08 ms |

### 2.3 Soak Test Memory Stability (4.7)
- Duration: `300` epochs with `20` nodes
- Memory Start: `184.74 MB`
- Memory End: `193.41 MB`
- Total Growth: `8.66 MB` (`29.57 KB/epoch`)

## 3. Conclusion & Delivery Readiness

All test suites, replay verifications, stress conditions, security regression checks, and soak tests have passed completely without deviation.
