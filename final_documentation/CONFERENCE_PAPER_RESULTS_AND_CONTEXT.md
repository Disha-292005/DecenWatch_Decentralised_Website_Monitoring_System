# DecenWatch: Conference Paper Context, Top 6 Results, Graphs, and Tables

This document provides the complete conference-paper-ready context, the **Top 6 empirical results**, the **Top 6 publication graphs**, and **6 formatted tables** for **DecenWatch**, all grounded strictly in verified serialized artifacts.

---

## 1. Conference Paper Context

### 1.1 Problem Statement & Motivation
Classical decentralized website monitoring oracles rely on flat majority voting (e.g., 51% or 67% BFT thresholds). Under adversarial conditions, colluding Sybil rings, flapping reporters, periodic on-off attackers, and subtle latency-drift adversaries can manipulate consensus verdicts or degrade quorum integrity. Meanwhile, naive ML detectors trained on raw latency ($response\_time\_ms$) misclassify honest geographically distributed nodes that exhibit wide baseline latency heterogeneity ($U(20, 200)\text{ ms}$) or transient network jitter (flaky dropout $U(0.05, 0.30)$).

### 1.2 System Architecture Summary
DecenWatch replaces flat majority voting with **ML-driven Proof-of-Reputation (PoR)** settled on an Ethereum-compatible EVM smart contract (`ProofOfReputation.sol`):
- **Probe & Cryptographic Signing**: Autonomous FastAPI nodes (`node_service/main.py`) probe target URLs (DNS, HTTP GET, SSL/TLS, SHA-256 content hash) and sign `MonitoringReport` payloads with Ed25519 keys (`node_service/src/monitoring_report.py`).
- **Batched Gossip & Streaming DoS Protection**: Nodes bundle epoch reports via `POST /reports/batch` with a strict **1 MB** chunked streaming body cap (HTTP 413 on overflow) and early canonical deduplication `(epoch, sender, url, sig_hash)` executed strictly after signature verification.
- **Wall-Clock Epoch Synchronization & Dynamic Sharding**: Epochs are derived deterministically from wall-clock time ($\lfloor t / T_{\text{epoch}} \rfloor$), preventing future-epoch freeze attacks. Targets are partitioned via $\text{SHA-256}(\text{url}) \bmod K$ across reputation-elected shard leaders.
- **ML Consensus & 4-Tier Mitigation**:
  - *Shipped Production Ensemble*: 8-feature Random Forest + Isolation Forest + Gradient Boosting Meta-Learner + PageRank/Degree Graph Anomaly.
  - *Candidate v3 (Shadow / Cutover)*: 12 scale-invariant, peer-normalized features (`DetectorFeatureExtractorV3`) with **Platt calibration** and SHA-256 model hash attestation (`9757ec17...`).
  - *EWMA & 4-Tier State Machine*: $\text{EWMA}_t = (1-\alpha)\text{EWMA}_{t-1} + \alpha S_t$ mapped to `PRIMARY` (`ALLOW`), `MONITORING` (`WARN`), `QUARANTINE`, and `SLASHED`.

### 1.3 Why Candidate v4 and RL Were Rejected (Negative Results)
A core scientific contribution of this work is rigorous, pre-registered ablation and negative-result reporting:
1. **Candidate v4 Rejected (`models/candidate_v4/NOT_ADOPTED.md`)**: Adding 4 causal temporal features (rolling latency slope, 20-epoch minority disagreement, top-3 peer correlation, 50-epoch drift) marginally improved subtle-drift and collusion AUC, but caused the **worst single honest node flag rate** to regress from **13.33% to 28.33%** (+15.00 pp), violating the safety gate.
2. **Reinforcement Learning Rejected (`rl_v4/DECISION.md`)**: Evaluating closed-loop PPO (10 discrete + 10 continuous seeds) and LinUCB against reactive attackers yielded a formal **NO-GO** verdict—RL failed to beat the static baseline on reward, containment speed, seed generalization, and sanity checks. All production throughput and latency gains came from **non-RL systems engineering** (HTTP batching + Candidate v3).

---

## 2. Top 6 Empirical Results

1. **Result 1 — Scale-Invariant Detection & Calibration Breakthrough (Candidate v3)**:
   Candidate v3 (12 scale-invariant features + Platt calibration) achieved **0.9864** ROC-AUC on `subtle_drift`, **0.9975** on `collusion`, **0.9997** on `blatant`, and **1.0000** on `flapping` and `onoff_adaptive` across 40 held-out wide-latency seeds ($20\text{–}200\text{ ms}$), while Platt scaling eliminated Isotonic Regression's discontinuous probability cliffs (`fig03`, `fig07`, `models/candidate_v4/NOT_ADOPTED.md`).

2. **Result 2 — Safety-First Static Operating Point ($\alpha=0.10, T_S=0.60, \text{offset}=+0.22$)**:
   Grid search over closed-loop static + reactive scenarios (`configs/operating_point.json`) selected $\alpha=0.10, T_S=0.60$ ($T_H=0.82, T_F=0.42$), achieving **0.0000% honest and flaky false quarantine** on TRAIN+VAL (with **32.53%** containment) and **41.35%** containment with **0.0008%** honest false quarantine and **0.0000%** flaky false quarantine on HELDOUT (`2000–2199`).

3. **Result 3 — Candidate v4 Safety Gate Rejection (Worst-Case Honest Fairness)**:
   Evaluating 16 causal features in Candidate v4 proved that historical rolling slopes penalize honest nodes recovering from transient jitter: despite higher AUCs (`0.9899` subtle drift, `0.9989` collusion), Candidate v4 failed the worst single honest node flag rate gate (**28.33%** vs v3's **13.33%**) and was formally rejected (`models/candidate_v4/NOT_ADOPTED.md`).

4. **Result 4 — Formal RL NO-GO Against Reactive Attackers (`rl_v4/DECISION.md`)**:
   Across 200 HELDOUT scenarios, `Best Static` ($\alpha=0.20, \text{offset}=+0.20$) achieved **36.4524** mean reward, outperforming `PPO Discrete` (**34.8119**, diff **-1.6405**, 95% CI `[-2.1016, -1.1895]`), `PPO Continuous` (**34.7947**), and `LinUCB Bandit` (**34.8963**). Only **1/10** seeds (Main) and **0/10** seeds (Stress) beat static, **8/10** seeds collapsed (`>90%` one profile), and PPO failed to beat `Modal Profile` (**36.47**) or `Random Policy` (**35.40**).

5. **Result 5 — Non-RL HTTP Batching & Runtime Latency Overhead**:
   All measured network and latency gains came from non-RL engineering: `/reports/batch` reduced HTTP requests per report by **98.0%** (`1.000` → `0.020` at $B=50$, raising throughput from `61.62` to `79.86 rep/s` at $B=10$ and `72.49 rep/s` at $B=50$; `perf/results/w2_results.json`) and cut cluster POSTs $10\times$ (`3,800` → `380` msgs/epoch; `deliverables/benchmarks.md`). Candidate v3 shadow overhead is **+4.52 ms p50** in engine micro-benchmarks ($N=20$: `60.17 ms` vs `64.70 ms`; `perf/final/REPORT.md`) and **+17.3 to +22.2 ms p50** in end-to-end consensus rounds (`150.07 ms` vs `172.23 ms`; `deliverables/benchmarks.md`).

6. **Result 6 — Replay Fidelity, Security Hardening & 25-Minute Soak Stability**:
   Closed-loop simulator replay matched the production engine to **`0.0000e+00`** max EWMA difference (`< 1e-9`, `100.0%` tier accuracy). All security regressions passed (epoch-freeze immunity, replay deduplication, Ed25519 signature enforcement, 1 MB HTTP streaming cap, >64 KB engine resilience, model hash attestation), and a **300-epoch / 25-minute soak test** at $N=20$ completed with **zero crashes** and a measured growth rate of **29.57 KB/epoch** (`184.74 MB` → `193.41 MB`, `+8.66 MB`; `perf/final/REPORT.md`).

---

## 3. Top 6 Publication Graphs

| Fig 1: Detector ROC-AUC (Shipped vs Candidate v3) | Fig 2: Containment vs False Quarantine |
|:---:|:---:|
| ![Detector Comparison AUC](graphs/fig03_detector_comparison_auc.png) | ![Containment and False Quarantine](graphs/fig05_containment_and_false_quarantine.png) |
| *Figure 1: ROC-AUC across attack types (`blatant`, `collusion`, `flapping`, `periodic`, `adaptive`, `subtle_drift`).* | *Figure 2: Attacker containment vs honest/flaky false quarantine at operating point.* |

| Fig 3: Calibration Cliff (Isotonic vs Platt) | Fig 4: Throughput, Latency & RL Comparison |
|:---:|:---:|
| ![Calibration Cliff](graphs/fig07_calibration_cliff_isotonic_vs_platt.png) | ![Throughput Latency RL](graphs/fig_throughput_latency_and_rl_comparison.png) |
| *Figure 3: Platt scaling eliminates Isotonic Regression's discontinuous probability cliffs.* | *Figure 4: Engine latency/throughput, non-RL HTTP batching gains, and RL NO-GO comparison.* |

| Fig 5: Closed-Loop RL vs Static Baselines (HELDOUT) | Fig 6: Security & Regression Test Matrix |
|:---:|:---:|
| ![RL vs Static Baselines](graphs/fig01_rl_controller_vs_static_baselines_heldout.png) | ![Security Test Suite Matrix](graphs/fig10_security_test_suite_matrix.png) |
| *Figure 5: 10-seed PPO discrete/continuous distributions vs static baselines on 200 HELDOUT scenarios.* | *Figure 6: Verification matrix across epoch-freeze, replay, signature, and payload bounds.* |

---

## 4. Tables to Include in the Conference Paper

### Table I: System Hardening & Broadcast Efficiency (`deliverables/benchmarks.md`, `perf/final/REPORT.md`)
| Category | Shipped Baseline | Hardened + Candidate v3 | Measured Improvement / Guarantee |
|:---|:---:|:---:|:---|
| **Broadcast Protocol** | Unbatched (`/report`) | Batched (`/reports/batch`) | **$10\times$ fewer cluster POSTs** (`3,800` → `380`/epoch); **-98.0% req/rep** (`1.000` → `0.020` at $B=50$) |
| **Body Size / Payload Limits** | Unbounded HTTP body | Chunked streaming cap | **1 MB HTTP limit** (HTTP 413); engine safe on **>64 KB** bloated reports |
| **Deduplication Ordering** | Key added pre-sig check | Key added post-sig check | **Immune to dedup-table poisoning**; idempotent retry handling |
| **Epoch Derivation** | Max received `epoch_id` | Wall-clock `int(time // dur)` | **Immune to future epoch-freeze** and stale backdated injection |
| **Consensus Latency ($N=20$)** | `60.17 ms` (micro) / `150.07 ms` (E2E) | `64.70 ms` (micro) / `172.23 ms` (E2E) | `+4.52 ms` (micro p50) / `+22.15 ms` (E2E p50); fits inside 5s epoch |

### Table II: Supervised Detector Comparison & Candidate v4 Rejection (`models/candidate_v4/NOT_ADOPTED.md`)
*Evaluated on 40 held-out seeds under wide heterogeneous base latency ($20\text{–}200\text{ ms}$).*
| Attack / Cohort | Candidate v3 AUC [95% CI] | Candidate v4 AUC [95% CI] | v3 Detect (`<0.80`) | v4 Detect (`<0.80`) | v3 Honest Flag | v4 Honest Flag |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **honest_only** | N/A | N/A | N/A | N/A | 0.47% | 0.83% |
| **flaky** | N/A | N/A | N/A | N/A | 0.47% | 0.95% |
| **blatant** | 0.9997 [0.9996, 0.9998] | 0.9999 [0.9998, 1.0000] | 99.23% | 99.96% | 0.48% | 0.74% |
| **subtle_drift** | 0.9864 [0.9845, 0.9882] | 0.9899 [0.9876, 0.9921] | 86.59% | 89.46% | 0.47% | 0.65% |
| **flapping** | 1.0000 [1.0000, 1.0000] | 1.0000 [0.9999, 1.0000] | 100.00% | 100.00% | 0.49% | 0.61% |
| **onoff_periodic** | 0.9828 [0.9808, 0.9848] | 0.9841 [0.9816, 0.9866] | 90.02% | 91.61% | 0.46% | 0.63% |
| **onoff_adaptive** | 1.0000 [1.0000, 1.0000] | 1.0000 [0.9999, 1.0000] | 100.00% | 100.00% | 0.48% | 0.74% |
| **collusion** | 0.9975 [0.9970, 0.9980] | 0.9989 [0.9986, 0.9991] | 93.62% | 95.76% | 0.45% | 0.75% |
| **Safety Gate: Worst Honest Node** | **13.33% (RETAINED)** | **28.33% (REJECTED)** | — | — | — | — |

### Table III: Static Operating Point Selection (`configs/operating_point.json`)
| Configuration | Parameters ($\alpha, T_S, \text{offset}$) | TRAIN+VAL Containment | TRAIN+VAL Honest / Flaky FQ | HELDOUT Containment | HELDOUT Honest / Flaky FQ |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Default Baseline** | `0.30, 0.38, +0.00` ($T_H=0.60, T_F=0.20$) | 31.47% | 0.0034% / 0.0370% | 38.22% | 0.0067% / 0.0028% |
| **Selected Production Point** | **`0.10, 0.60, +0.22`** ($T_H=0.82, T_F=0.42$) | **32.53%** | **0.0000% / 0.0000%** | **41.35%** | **0.0008% / 0.0000%** |

### Table IV: Closed-Loop RL Controller Formal Evaluation (`rl_v4/DECISION.md`, `rl_v4/artifacts/evaluation_results.json`)
| Criterion | Requirement | Observed Main | Observed Stress | Verdict |
|:---|:---|:---:|:---:|:---:|
| **(i) Paired Bootstrap Advantage** | 95% CI strictly $>0$ on Reward & Time-Above-Threshold | $\Delta R$: `[-2.10, -1.19]`<br/>$\Delta T$: `[-0.02, -0.01]` | $\Delta R$: `[-2.02, -1.06]`<br/>$\Delta T$: `[-0.03, -0.01]` | **FAIL** |
| **(ii) Seed Generalization & Collapse** | $\ge 7/10$ seeds beat static; $\le 2/10$ collapse ($>90\%$ 1 profile) | Beat: `1/10`<br/>Collapsed: `8/10` | Beat: `0/10`<br/>Collapsed: `8/10` | **FAIL** |
| **(iii) False Quarantine & Worst-Case** | HFQ diff $\le +0.5$ pp; worst honest node not worse | HFQ: `+0.029 pp`<br/>Worst: `0.1500` vs `0.1000` | HFQ: `+0.016 pp`<br/>Worst: `0.1000` vs `0.0833` | **FAIL** |
| **(iv) Threat Model Invariance** | Criteria (i)–(iii) hold under both Main and Stress | FAIL | FAIL | **FAIL** |
| **(v) Sanity Runs Beaten** | PPO beats Modal, Random, and Shuffled Observations | PPO (`34.81`) vs Modal (`36.47`), Random (`35.40`), Shuffled (`33.27`) | N/A | **FAIL** |

### Table V: Summary Across All 5 RL Decision Surfaces (`deliverables/SUMMARY.md`, `rl/results/RESULTS.md`)
| Decision Point | RL Method Evaluated | Deployed / Recommended Baseline | Empirical Finding |
|:---|:---|:---|:---|
| **1. Reputation Controller** | PPO (Discrete/Continuous), LinUCB | Static (`α=0.10, T_S=0.60, off=+0.22`) | **NO-GO**: Best Static (`36.45`) beats PPO (`34.81`) & LinUCB (`34.90`) |
| **2. Gossip Fanout** | Contextual Bandit fanout | Non-RL HTTP batching (`/reports/batch`) | **NON-RL GAIN**: `-98.0%` req/rep (`1.000` → `0.020`) without RL |
| **3. Adaptive Probing** | RL dynamic cadence | Fixed-interval round-robin probing | **NO RL ADVANTAGE**: Deterministic cadence avoids coverage gaps |
| **4. Early-Exit Gating / Commit** | Cost-constrained Bandit / DP | Full ensemble + periodic epoch commit | **NO RL ADVANTAGE**: Batch inference is `0.21 ms` (`perf/results/w4_results.json`) |
| **5. Shard Reshuffling / Attacker** | MDP / Adversarial RL | Static timer (`k=3`) + domain generators | **NO RL ADVANTAGE**: Deterministic reshuffling preserves BFT margin |

### Table VI: Engine Micro-Benchmark & 25-Minute Soak Test (`perf/final/REPORT.md`, `perf/final/latency_throughput.json`)
| Fleet Size | Shipped p50 / p95 (Throughput) | Shadow v3 p50 / p95 (Throughput) | Cutover v3 p50 / p95 (Throughput) | Shadow Overhead |
|:---:|:---:|:---:|:---:|:---:|
| **$N=10$** | 58.03 / 60.18 ms (`171.6 rep/s`) | 60.71 / 63.84 ms (`164.5 rep/s`) | 60.93 / 62.28 ms (`164.4 rep/s`) | `+2.67 ms` |
| **$N=20$** | 60.17 / 62.03 ms (`331.7 rep/s`) | 64.70 / 76.85 ms (`303.3 rep/s`) | 63.82 / 68.88 ms (`310.8 rep/s`) | `+4.52 ms` |
| **$N=50$** | 67.82 / 70.59 ms (`736.5 rep/s`) | 75.89 / 77.04 ms (`657.2 rep/s`) | 75.49 / 78.35 ms (`662.5 rep/s`) | `+8.08 ms` |
| **Soak ($N=20$)** | **300 epochs @ 5 s (25 min)** | Start: `184.74 MB` → End: `193.41 MB` | Total Growth: `+8.66 MB` (`29.57 KB/epoch`) | **0 crashes** |
